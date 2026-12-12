from __future__ import annotations

import io
import logging
import re
import zipfile
from typing import Any, Dict, List, Optional, Set
import xml.etree.ElementTree as ET

from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.services.metadata_extractor import parse_header_metadata

logger = logging.getLogger(__name__)

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _clean_text(value: str) -> str:
    lines = [ln.strip() for ln in value.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _extract_table_python_docx(table: Table) -> List[str]:
    rows_out: List[str] = []
    for row in table.rows:
        seen_tcs: Set[int] = set()
        cells: List[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            cell_parts = [_clean_text(p.text) for p in cell.paragraphs if _clean_text(p.text)]
            for nested in cell.tables:
                cell_parts.extend(_extract_table_python_docx(nested))
            cell_text = " ".join(cell_parts).strip()
            if cell_text:
                cells.append(cell_text)
        if cells:
            rows_out.append(" | ".join(cells))
    return rows_out


def _extract_from_python_docx(raw: bytes) -> str:
    doc = DocxDocument(io.BytesIO(raw))
    parts: List[str] = []

    def walk_container(container_el) -> None:
        for child in container_el:
            tag = child.tag
            if tag == qn("w:p"):
                txt = _clean_text(Paragraph(child, doc).text)
                if txt:
                    parts.append(txt)
            elif tag == qn("w:tbl"):
                parts.extend(_extract_table_python_docx(Table(child, doc)))
            elif tag == qn("w:sdt"):
                sdt_content = child.find(qn("w:sdtContent"))
                if sdt_content is not None:
                    walk_container(sdt_content)

    walk_container(doc.element.body)

    # Extract deduplicated section headers & footers
    seen_hf: Set[str] = set()
    hf_parts: List[str] = []
    for section in doc.sections:
        for container in (section.header, section.footer):
            if container is None or container.is_linked_to_previous:
                continue
            local_lines: List[str] = []
            for p in container.paragraphs:
                txt = _clean_text(p.text)
                if txt:
                    local_lines.append(txt)
            for tbl in container.tables:
                local_lines.extend(_extract_table_python_docx(tbl))
            block = "\n".join(local_lines).strip()
            if block and block not in seen_hf:
                seen_hf.add(block)
                hf_parts.append(block)

    combined = [*parts, *hf_parts]
    return "\n\n".join(combined).strip()


def _xml_paragraph_text(p_el: ET.Element) -> str:
    buf: List[str] = []
    for elem in p_el.iter():
        name = _local_name(elem.tag)
        if name == "t" and elem.text:
            buf.append(elem.text)
        elif name == "tab":
            buf.append("\t")
        elif name in ("br", "cr"):
            buf.append("\n")
    return _clean_text("".join(buf))


def _xml_table_rows(tbl_el: ET.Element) -> List[str]:
    rows_out: List[str] = []
    for tr in tbl_el:
        if _local_name(tr.tag) != "tr":
            continue
        cells: List[str] = []
        for tc in tr:
            if _local_name(tc.tag) != "tc":
                continue
            tc_parts: List[str] = []
            for child in tc:
                cname = _local_name(child.tag)
                if cname == "p":
                    txt = _xml_paragraph_text(child)
                    if txt:
                        tc_parts.append(txt)
                elif cname == "tbl":
                    tc_parts.extend(_xml_table_rows(child))
            cell_txt = " ".join(tc_parts).strip()
            if cell_txt:
                cells.append(cell_txt)
        if cells:
            rows_out.append(" | ".join(cells))
    return rows_out


def _extract_xml_container_parts(root: ET.Element) -> List[str]:
    parts: List[str] = []

    def walk(node: ET.Element) -> None:
        for child in node:
            cname = _local_name(child.tag)
            if cname == "p":
                txt = _xml_paragraph_text(child)
                if txt:
                    parts.append(txt)
            elif cname == "tbl":
                parts.extend(_xml_table_rows(child))
            elif cname == "sdt":
                for sub in child:
                    if _local_name(sub.tag) == "sdtContent":
                        walk(sub)
            elif cname == "body":
                walk(child)

    body = next((ch for ch in root if _local_name(ch.tag) == "body"), None)
    walk(body if body is not None else root)
    return parts


def _resolve_main_document_member(zf: zipfile.ZipFile, name_map: Dict[str, str], filename: str) -> str:
    # 1. Inspect _rels/.rels for any officeDocument relationship (Transitional or Strict OOXML)
    rels_key = name_map.get("_rels/.rels")
    if rels_key:
        try:
            rels_root = ET.fromstring(zf.read(rels_key))
            for rel in rels_root:
                if _local_name(rel.tag) != "Relationship":
                    continue
                rel_type = (rel.attrib.get("Type") or "").strip().lower()
                if rel_type.endswith("/officedocument"):
                    target = (rel.attrib.get("Target") or "").replace("\\", "/").lstrip("/").lower()
                    if target in name_map:
                        return name_map[target]
                    raise ValueError(
                        f"Invalid DOCX '{filename}': relationship target '{rel.attrib.get('Target')}' is missing from archive."
                    )
        except ET.ParseError as exc:
            raise ValueError(f"Corrupted DOCX '{filename}': malformed '_rels/.rels' metadata ({exc}).") from exc

    # 2. Check [Content_Types].xml for main WordprocessingML override
    ct_key = name_map.get("[content_types].xml")
    if ct_key:
        try:
            ct_root = ET.fromstring(zf.read(ct_key))
            for ov in ct_root:
                if _local_name(ov.tag) != "Override":
                    continue
                ctype = (ov.attrib.get("ContentType") or "").lower()
                if "wordprocessingml.document.main" in ctype:
                    part = (ov.attrib.get("PartName") or "").replace("\\", "/").lstrip("/").lower()
                    if part in name_map:
                        return name_map[part]
        except ET.ParseError as exc:
            raise ValueError(f"Corrupted DOCX '{filename}': malformed '[Content_Types].xml' ({exc}).") from exc

    # 3. Direct fallback to word/document.xml only if package looks like WordprocessingML
    if "word/document.xml" in name_map:
        return name_map["word/document.xml"]

    raise ValueError(
        f"Invalid DOCX '{filename}': missing 'word/document.xml' and valid officeDocument relationship."
    )


def _extract_via_ooxml_xml(zf: zipfile.ZipFile, name_map: Dict[str, str], filename: str) -> str:
    main_member = _resolve_main_document_member(zf, name_map, filename)
    try:
        doc_root = ET.fromstring(zf.read(main_member))
    except ET.ParseError as exc:
        raise ValueError(f"Corrupted DOCX '{filename}': malformed XML in '{main_member}' ({exc}).") from exc

    parts = _extract_xml_container_parts(doc_root)

    seen_hf: Set[str] = set()
    for lower_name in sorted(name_map):
        if lower_name.startswith(("word/header", "word/footer")) and lower_name.endswith(".xml"):
            try:
                hf_root = ET.fromstring(zf.read(name_map[lower_name]))
                hf_text = "\n".join(_extract_xml_container_parts(hf_root)).strip()
                if hf_text and hf_text not in seen_hf:
                    seen_hf.add(hf_text)
                    parts.append(hf_text)
            except ET.ParseError:
                continue

    return "\n\n".join(parts).strip()


def extract_docx_text(raw: bytes, filename: str = "document.docx") -> str:
    """
    Validate and extract readable text from a DOCX archive.
    1. Validates ZIP/OOXML structure and rejects encrypted, legacy .doc, corrupted, or renamed non-DOCX files.
    2. Uses python-docx in reading order (paragraphs, headings, tables, content controls, headers/footers).
    3. Falls back to namespace-agnostic OOXML XML parsing for Strict OOXML or non-standard _rels/.rels packages.
    """
    if not raw:
        raise ValueError("Uploaded DOCX file is empty (0 bytes).")

    if raw[:8] == _OLE2_MAGIC:
        raise ValueError(
            f"DOCX '{filename}' appears to be encrypted/password-protected or a legacy binary .doc file."
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(
            f"Invalid DOCX '{filename}': not a valid ZIP/OOXML archive (corrupted or renamed from another format)."
        ) from exc

    with zf:
        name_map: Dict[str, str] = {
            name.replace("\\", "/").lstrip("/").lower(): name
            for name in zf.namelist()
            if not name.endswith("/")
        }

        if "xl/workbook.xml" in name_map and "word/document.xml" not in name_map:
            raise ValueError(f"Invalid DOCX '{filename}': archive is an Excel workbook (.xlsx), not a Word document.")
        if "ppt/presentation.xml" in name_map and "word/document.xml" not in name_map:
            raise ValueError(f"Invalid DOCX '{filename}': archive is a PowerPoint deck (.pptx), not a Word document.")
        if "[content_types].xml" not in name_map and "word/document.xml" not in name_map:
            raise ValueError(
                f"Corrupted DOCX '{filename}': missing required '[Content_Types].xml' and 'word/document.xml'."
            )

        # Primary extraction via python-docx
        pydocx_error: Optional[Exception] = None
        try:
            extracted = _extract_from_python_docx(raw)
            if extracted:
                return extracted
        except Exception as exc:
            pydocx_error = exc
            logger.warning("python-docx failed on '%s' (%s); attempting OOXML XML recovery", filename, exc)

        # Fallback OOXML XML extraction (handles Strict OOXML / non-standard _rels/.rels)
        try:
            extracted = _extract_via_ooxml_xml(zf, name_map, filename)
        except ValueError:
            raise
        except Exception as exc:
            detail = f"{pydocx_error}; XML fallback: {exc}" if pydocx_error else str(exc)
            raise ValueError(f"Failed to parse DOCX '{filename}': {detail}") from exc

        if not extracted:
            raise ValueError(f"DOCX '{filename}' contains no extractable text.")
        return extracted


def extract_docx_metadata(raw: bytes, filename: str, extracted_text: str) -> Dict[str, Any]:
    """Extract DOCX title (core_properties -> Title/Heading 1 -> first paragraph), authors, and affiliations."""
    core_title = ""
    heading_title = ""
    try:
        doc = DocxDocument(io.BytesIO(raw))
        core_title = str(doc.core_properties.title or "").strip()
        for p in doc.paragraphs[:15]:
            txt = _clean_text(p.text)
            if not txt:
                continue
            style_name = str(getattr(p.style, "name", "") or "").strip().lower()
            if style_name in ("title", "heading 1") and not re.match(r"^(?:abstract|1\.?\s+introduction)\b", txt, re.I):
                heading_title = txt
                break
    except Exception:
        pass

    chosen_title = core_title if core_title.lower() not in {"", "word document", "document", "title", filename.lower()} else heading_title
    lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
    return parse_header_metadata(lines, filename=filename, core_title=chosen_title)
