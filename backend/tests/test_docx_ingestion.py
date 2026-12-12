from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from docx import Document as DocxDocument

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models import QueryRequest  # noqa: E402
from app.services import ingestor, rag_engine  # noqa: E402
from app.services.docx_extractor import extract_docx_text  # noqa: E402
from app.services.graph_store import KnowledgeGraphStore  # noqa: E402
from app.services.vector_store import HybridVectorStore  # noqa: E402


def _make_standard_docx_bytes(builder_fn) -> bytes:
    doc = DocxDocument()
    builder_fn(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_zip_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)
    return buf.getvalue()


class DocxExtractionUnitTests(unittest.TestCase):
    def test_1_normal_docx_paragraphs(self) -> None:
        raw = _make_standard_docx_bytes(
            lambda d: [
                d.add_paragraph("First paragraph explaining KnowledgeMesh architecture."),
                d.add_paragraph(""),
                d.add_paragraph("Second paragraph describing FAISS vector indexing."),
            ]
        )
        text, ext = ingestor.parse_uploaded_bytes("normal.docx", raw)
        self.assertEqual(ext, "docx")
        self.assertIn("First paragraph explaining KnowledgeMesh architecture.", text)
        self.assertIn("Second paragraph describing FAISS vector indexing.", text)

    def test_2_headings_and_multiple_tables_reading_order(self) -> None:
        def build(d: DocxDocument) -> None:
            d.add_heading("Section 1: Pipeline Overview", level=1)
            d.add_paragraph("Introductory paragraph before first table.")
            t1 = d.add_table(rows=2, cols=2)
            t1.cell(0, 0).text = "Component"
            t1.cell(0, 1).text = "Role"
            t1.cell(1, 0).text = "FAISS"
            t1.cell(1, 1).text = "Dense Vector Search"
            d.add_heading("Section 2: Metrics", level=2)
            t2 = d.add_table(rows=2, cols=2)
            t2.cell(0, 0).text = "Metric"
            t2.cell(0, 1).text = "Threshold"
            t2.cell(1, 0).text = "PSI"
            t2.cell(1, 1).text = "0.25"

        raw = _make_standard_docx_bytes(build)
        text = extract_docx_text(raw, "headings_tables.docx")
        idx_h1 = text.index("Section 1: Pipeline Overview")
        idx_t1 = text.index("FAISS | Dense Vector Search")
        idx_h2 = text.index("Section 2: Metrics")
        idx_t2 = text.index("PSI | 0.25")
        self.assertLess(idx_h1, idx_t1)
        self.assertLess(idx_t1, idx_h2)
        self.assertLess(idx_h2, idx_t2)

    def test_3_unicode_and_special_symbols(self) -> None:
        sample = "Drift Δ ≥ 0.25 · α=0.05 · Cost €1,200 — 日本語テスト · Ω-metrics"
        raw = _make_standard_docx_bytes(lambda d: d.add_paragraph(sample))
        text = extract_docx_text(raw, "unicode.docx")
        self.assertIn("Δ ≥ 0.25", text)
        self.assertIn("日本語テスト", text)
        self.assertIn("Ω-metrics", text)

    def test_4_multiple_sections_with_headers_and_footers(self) -> None:
        def build(d: DocxDocument) -> None:
            s1 = d.sections[0]
            s1.header.paragraphs[0].text = "IEEE DataWatch Technical Report"
            s1.footer.paragraphs[0].text = "Confidential Internal Draft"
            d.add_paragraph("Body text in section one.")
            s2 = d.add_section()
            s2.header.is_linked_to_previous = False
            s2.header.paragraphs[0].text = "Appendix Header"
            d.add_paragraph("Body text in section two.")

        raw = _make_standard_docx_bytes(build)
        text = extract_docx_text(raw, "multisection.docx")
        self.assertIn("Body text in section one.", text)
        self.assertIn("Body text in section two.", text)
        self.assertIn("IEEE DataWatch Technical Report", text)
        self.assertIn("Confidential Internal Draft", text)
        self.assertIn("Appendix Header", text)

    def test_5_empty_docx_rejected(self) -> None:
        empty_doc_bytes = _make_standard_docx_bytes(lambda d: d.add_paragraph("   "))
        with self.assertRaises(ValueError) as ctx1:
            extract_docx_text(empty_doc_bytes, "empty.docx")
        self.assertIn("no extractable text", str(ctx1.exception).lower())

        with self.assertRaises(ValueError) as ctx2:
            ingestor.parse_uploaded_bytes("zero.docx", b"")
        self.assertIn("empty", str(ctx2.exception).lower())

    def test_6_corrupted_docx_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx1:
            extract_docx_text(b"PK\x03\x04corrupted_zip_payload_without_central_dir", "broken.docx")
        self.assertIn("not a valid zip", str(ctx1.exception).lower())

        malformed_xml_zip = _make_zip_bytes(
            {
                "[Content_Types].xml": "<Types/>",
                "word/document.xml": "<w:document><w:body><w:p>unclosed",
            }
        )
        with self.assertRaises(ValueError) as ctx2:
            extract_docx_text(malformed_xml_zip, "badxml.docx")
        self.assertIn("malformed xml", str(ctx2.exception).lower())

    def test_7_non_docx_renamed_as_docx_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx_txt:
            ingestor.parse_uploaded_bytes("fake.docx", b"Just plain text renamed to docx.")
        self.assertIn("not a valid zip", str(ctx_txt.exception).lower())

        fake_xlsx = _make_zip_bytes(
            {
                "[Content_Types].xml": "<Types/>",
                "xl/workbook.xml": "<workbook/>",
            }
        )
        with self.assertRaises(ValueError) as ctx_xlsx:
            ingestor.parse_uploaded_bytes("sheet.docx", fake_xlsx)
        self.assertIn("excel workbook", str(ctx_xlsx.exception).lower())

        encrypted_ole2 = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64
        with self.assertRaises(ValueError) as ctx_enc:
            ingestor.parse_uploaded_bytes("locked.docx", encrypted_ole2)
        self.assertIn("encrypted", str(ctx_enc.exception).lower())

    def test_8_strict_ooxml_and_missing_or_invalid_relationships(self) -> None:
        # 8a. Strict OOXML (purl.oclc.org relationship) — triggers python-docx KeyError, recovered by OOXML XML extractor
        strict_docx = _make_zip_bytes(
            {
                "[Content_Types].xml": (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    '<Override PartName="/word/document.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                    "</Types>"
                ),
                "_rels/.rels": (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument" '
                    'Target="/word/document.xml"/>'
                    "</Relationships>"
                ),
                "word/document.xml": (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/2006/main">'
                    "<w:body>"
                    "<w:p><w:r><w:t>DATAWATCH IEEE Architecture Paper</w:t></w:r></w:p>"
                    "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>"
                    "<w:tc><w:p><w:r><w:t>PSI Drift</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
                    "</w:body></w:document>"
                ),
            }
        )
        extracted_strict = extract_docx_text(strict_docx, "DATAWATCH(IEEE).docx")
        self.assertIn("DATAWATCH IEEE Architecture Paper", extracted_strict)
        self.assertIn("Metric | PSI Drift", extracted_strict)

        # 8b. Missing _rels/.rels with valid word/document.xml — recovered cleanly
        no_rels_docx = _make_zip_bytes(
            {
                "[Content_Types].xml": "<Types/>",
                "word/document.xml": (
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>Recovered body without rels</w:t></w:r></w:p></w:body></w:document>"
                ),
            }
        )
        self.assertIn("Recovered body without rels", extract_docx_text(no_rels_docx, "norels.docx"))

        # 8c. Broken relationship pointing to missing XML target — must fail meaningfully
        broken_rel_docx = _make_zip_bytes(
            {
                "[Content_Types].xml": "<Types/>",
                "_rels/.rels": (
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                    'Target="word/nonexistent.xml"/>'
                    "</Relationships>"
                ),
            }
        )
        with self.assertRaises(ValueError) as ctx_broken:
            extract_docx_text(broken_rel_docx, "broken_rel.docx")
        self.assertIn("missing from archive", str(ctx_broken.exception).lower())


class DocxIngestionPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_docx_full_pipeline_indexing_and_retrieval(self) -> None:
        # Strict OOXML DOCX triggering fallback parser, then running through full chunking -> FAISS -> graph -> retrieval
        strict_docx = _make_zip_bytes(
            {
                "[Content_Types].xml": "<Types/>",
                "_rels/.rels": (
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument" '
                    'Target="word/document.xml"/>'
                    "</Relationships>"
                ),
                "word/document.xml": (
                    '<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/2006/main">'
                    "<w:body>"
                    "<w:p><w:r><w:t>DataWatch IEEE system detects Population Stability Index (PSI) drift across ML pipelines.</w:t></w:r></w:p>"
                    "<w:p><w:r><w:t>FastAPI orchestrates drift checks and publishes alerts when PSI exceeds 0.25.</w:t></w:r></w:p>"
                    "</w:body></w:document>"
                ),
            }
        )

        def fake_embed_batch(texts: list[str]) -> np.ndarray:
            arr = np.zeros((len(texts), 384), dtype=np.float32)
            for idx, text in enumerate(texts):
                arr[idx, idx % 8] = 1.0
                if "psi" in text.lower() or "datawatch" in text.lower():
                    arr[idx, 0] = 2.0
                arr[idx] /= np.linalg.norm(arr[idx])
            return arr

        async def fake_embed_async(texts: list[str]) -> np.ndarray:
            return fake_embed_batch(texts)

        mock_kg = (
            {
                "entities": [
                    {"name": "DataWatch", "type": "System", "description": "ML drift monitoring platform"},
                    {"name": "PSI", "type": "Metric", "description": "Population Stability Index"},
                    {"name": "FastAPI", "type": "Technology", "description": "Backend orchestration framework"},
                ],
                "relations": [
                    {"source": "DataWatch", "relation": "MONITORS", "target": "PSI", "description": "Tracks drift threshold 0.25"},
                    {"source": "FastAPI", "relation": "ORCHESTRATES", "target": "DataWatch", "description": "Runs drift checks"},
                ],
            },
            "google/gemma-4-26b-a4b-it:free",
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gs = KnowledgeGraphStore(data_dir=tmp)
            vs = HybridVectorStore(data_dir=tmp)

            with patch("app.services.vector_store.embedding_service.embed_texts", new=fake_embed_async), \
                 patch.object(ingestor, "graph_store", gs), \
                 patch.object(ingestor, "vector_store", vs), \
                 patch.object(ingestor.llm_client, "extract_knowledge_graph", new=AsyncMock(return_value=mock_kg)), \
                 patch.object(rag_engine, "graph_store", gs), \
                 patch.object(rag_engine, "vector_store", vs), \
                 patch.object(rag_engine.embedding_service, "embed_query", new=AsyncMock(return_value=fake_embed_batch(["DataWatch PSI drift"])[0])):

                text, ext = ingestor.parse_uploaded_bytes("DATAWATCH(IEEE).docx", strict_docx)
                self.assertEqual(ext, "docx")

                res = await ingestor.ingest_document(
                    title="DATAWATCH(IEEE).docx",
                    text=text,
                    source_type=ext,
                    extract_with_llm=True,
                )
                self.assertEqual(res["vector_status"], "indexed")
                self.assertEqual(res["graph_status"], "indexed")
                self.assertGreaterEqual(res["actual_chunk_count"], 1)
                self.assertEqual(vs.chunk_index.ntotal, res["actual_chunk_count"])
                self.assertEqual(gs.graph.number_of_nodes(), 3)
                self.assertEqual(gs.graph.number_of_edges(), 2)

                ctx = await rag_engine.retrieve_context(
                    QueryRequest(question="What drift metric does DataWatch monitor?", mode="hybrid", graph_hops=2)
                )
                self.assertEqual(ctx["chunks"][0]["doc_title"], "DATAWATCH(IEEE).docx")
                self.assertGreaterEqual(len(ctx["subgraph"]["nodes"]), 2)


if __name__ == "__main__":
    unittest.main()
