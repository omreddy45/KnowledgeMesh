from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.main import app  # noqa: E402
from app.models import ChunkRecord, QueryRequest  # noqa: E402
from app.services import rag_engine  # noqa: E402
from app.services.graph_store import KnowledgeGraphStore  # noqa: E402
from app.services.query_router import classify_query, extract_content_tokens  # noqa: E402
from app.services.vector_store import HybridVectorStore, _tokenize  # noqa: E402


class QueryRouterTests(unittest.TestCase):
    def test_intent_classification_all_six_categories(self) -> None:
        g1 = classify_query("hi")
        g2 = classify_query("Hii how are you")
        self.assertEqual(g1.intent, "greeting")
        self.assertTrue(g1.skip_retrieval)
        self.assertEqual(g2.intent, "greeting")
        self.assertTrue(g2.skip_retrieval)

        doc_q = classify_query("Summarize the DataWatch architecture document")
        self.assertEqual(doc_q.intent, "document_question")
        self.assertFalse(doc_q.skip_retrieval)

        ent_q = classify_query("What is KnowledgeMesh?")
        self.assertEqual(ent_q.intent, "entity_question")
        self.assertFalse(ent_q.skip_retrieval)

        rel_q = classify_query("How is the Drift Engine connected to the backend?")
        self.assertEqual(rel_q.intent, "relationship_question")
        self.assertFalse(rel_q.skip_retrieval)

        tech_q = classify_query("Which technologies are used in the frontend?")
        self.assertEqual(tech_q.intent, "technical_question")
        self.assertTrue(tech_q.is_tech_stack_query)

        ooc_q = classify_query("What is the best recipe for banana bread?")
        self.assertEqual(ooc_q.intent, "out_of_context")
        self.assertFalse(ooc_q.skip_retrieval)

    def test_bm25_tokenizer_strips_stopwords(self) -> None:
        tokens = _tokenize("What is the best recipe for banana bread?")
        self.assertNotIn("what", tokens)
        self.assertNotIn("is", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("for", tokens)
        self.assertIn("recipe", tokens)
        self.assertIn("banana", tokens)
        self.assertIn("bread", tokens)


class RetrievalFilteringAndRoutingTests(unittest.TestCase):
    def test_greeting_skips_retrieval_and_llm_in_compare_and_stream(self) -> None:
        async def _run():
            with (
                patch.object(rag_engine.embedding_service, "embed_query", new_callable=AsyncMock) as mock_embed,
                patch.object(rag_engine.llm_client, "chat_complete", new_callable=AsyncMock) as mock_chat,
            ):
                cmp_res = await rag_engine.compare_all_modes("Hii how are you")
                self.assertEqual(cmp_res["intent"], "greeting")
                for m in ("vector", "graph", "hybrid"):
                    panel = cmp_res["results"][m]
                    self.assertTrue(panel["retrieval_skipped"])
                    self.assertEqual(panel["chunk_count"], 0)
                    self.assertEqual(panel["node_count"], 0)
                    self.assertEqual(panel["retrieval_ms"], 0.0)
                    self.assertEqual(panel["llm_ms"], 0.0)

                events = []
                async for raw in rag_engine.stream_graphrag_answer(
                    QueryRequest(question="hello", mode="hybrid")
                ):
                    events.append(json.loads(raw))

                types = [e["type"] for e in events]
                self.assertIn("token", types)
                self.assertIn("done", types)
                self.assertEqual(events[-1]["retrieval_ms"], 0.0)
                mock_embed.assert_not_called()
                mock_chat.assert_not_called()

        asyncio.run(_run())

    def test_chunk_filtering_removes_low_relevance_and_bm25_collision_chunks(self) -> None:
        weak = {
            "chunk": ChunkRecord(chunk_id="c1", doc_id="d1", doc_title="Doc", chunk_index=0, text="unrelated"),
            "rrf_score": 0.016,
            "dense_score": 0.47,
            "bm25_score": 0.0,
        }
        accidental_bm25 = {
            "chunk": ChunkRecord(chunk_id="c_year", doc_id="d1", doc_title="Doc", chunk_index=1, text="Sculley et al. (2022)"),
            "rrf_score": 0.016,
            "dense_score": 0.41,
            "bm25_score": 5.27,
        }
        strong_dense = {
            "chunk": ChunkRecord(chunk_id="c2", doc_id="d1", doc_title="Doc", chunk_index=2, text="Drift Engine connects to FastAPI"),
            "rrf_score": 0.032,
            "dense_score": 0.72,
            "bm25_score": 0.0,
        }
        strong_bm25 = {
            "chunk": ChunkRecord(chunk_id="c3", doc_id="d1", doc_title="Doc", chunk_index=3, text="React Vite TypeScript frontend"),
            "rrf_score": 0.025,
            "dense_score": 0.52,
            "bm25_score": 6.4,
        }
        filtered = rag_engine._filter_chunks([weak, accidental_bm25, strong_dense, strong_bm25])
        self.assertEqual([c["chunk"].chunk_id for c in filtered], ["c2", "c3"])

    def test_document_question_excludes_unrelated_filler_chunks(self) -> None:
        route = classify_query("Summarize the Subject Registration document")
        self.assertEqual(route.intent, "document_question")
        self.assertEqual(route.content_tokens, {"subject", "registration"})

        fake_docs = {
            "doc_reg": {"doc_id": "doc_reg", "title": "Subject Registration Final.pdf"},
            "doc_dw": {"doc_id": "doc_dw", "title": "DataWatch_Frontend_Building_Prompt.md"},
        }
        candidates = [
            {
                "chunk": ChunkRecord(chunk_id="r1", doc_id="doc_reg", doc_title="Subject Registration Final.pdf", chunk_index=0, text="Course registration"),
                "rrf_score": 0.032,
                "dense_score": 0.659,
                "bm25_score": 14.3,
            },
            {
                "chunk": ChunkRecord(chunk_id="dw1", doc_id="doc_dw", doc_title="DataWatch_Frontend_Building_Prompt.md", chunk_index=0, text="DataWatch UI"),
                "rrf_score": 0.015,
                "dense_score": 0.62,
                "bm25_score": 0.0,
            },
        ]
        with patch.object(rag_engine.vector_store, "documents", fake_docs):
            kept = rag_engine._filter_chunks(candidates, route=route)
        self.assertEqual([c["chunk"].chunk_id for c in kept], ["r1"])

    def test_graph_expansion_prunes_unrelated_entities_and_bridge_paths(self) -> None:
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                store = KnowledgeGraphStore(data_dir=Path(tmp))
                store.graph.add_node("n_dw", name="DataWatch", type="System", description="ML observability", doc_ids=["d_dw"], aliases=[])
                store.graph.add_node("n_de", name="Drift Engine", type="System", description="Detects drift", doc_ids=["d_dw"], aliases=[])
                store.graph.add_node("n_be", name="FastAPI Backend", type="System", description="API backend", doc_ids=["d_dw"], aliases=[])
                store.graph.add_node("n_noise", name="Vedant Narkhede", type="Person", description="Student registration", doc_ids=["d_reg"], aliases=[])
                store.graph.add_node("n_vit", name="Vishwakarma Institute", type="Organization", description="College", doc_ids=["d_reg"], aliases=[])

                store.graph.add_edge("n_de", "n_dw", type="PART_OF", description="Module of DataWatch", weight=1.0, doc_id="d_dw")
                store.graph.add_edge("n_de", "n_be", type="CONNECTS_TO", description="Reports drift via API", weight=1.0, doc_id="d_dw")
                store.graph.add_edge("n_dw", "n_noise", type="MENTIONS", description="Cross-doc noise", weight=1.0, doc_id="d_reg")
                store.graph.add_edge("n_noise", "n_vit", type="ENROLLED_AT", description="Registration", weight=1.0, doc_id="d_reg")

                # 1. Empty seeds for unknown entity ("What is KnowledgeMesh?") -> empty subgraph
                empty_sub = await store.expand_subgraph([], hops=2, query_tokens={"knowledgemesh"}, entity_scores={})
                self.assertEqual(empty_sub["nodes"], [])
                self.assertEqual(empty_sub["edges"], [])
                self.assertEqual(empty_sub["paths"], [])

                # 2. Drift Engine -> FastAPI Backend keeps same-doc relevant path, prunes cross-doc student node
                q_toks = extract_content_tokens("How is the Drift Engine connected to the backend?")
                sub = await store.expand_subgraph(
                    ["n_de", "n_be"],
                    hops=2,
                    query_tokens=q_toks,
                    entity_scores={"n_de": 0.8, "n_be": 0.75, "n_dw": 0.65, "n_noise": 0.1, "n_vit": 0.1},
                )
                node_names = {n["name"] for n in sub["nodes"]}
                self.assertIn("Drift Engine", node_names)
                self.assertIn("FastAPI Backend", node_names)
                self.assertNotIn("Vedant Narkhede", node_names)
                self.assertNotIn("Vishwakarma Institute", node_names)
                for path in sub["paths"]:
                    self.assertNotIn("Vedant Narkhede", path)

        asyncio.run(_run())

    def test_prompt_formatting_for_tech_stack_and_missing_context(self) -> None:
        tech_route = classify_query("Which technologies are used in the frontend?")
        msgs = rag_engine._build_rag_prompt(
            "Which technologies are used in the frontend?",
            chunks=[],
            subgraph={"nodes": [], "edges": [], "paths": []},
            mode="hybrid",
            route=tech_route,
        )
        system = msgs[0]["content"]
        self.assertIn("Programming Languages", system)
        self.assertIn("Styling and Design Systems", system)
        self.assertIn("NEVER classify fonts", system)
        self.assertIn("NO RETRIEVED EVIDENCE", system)

    def test_empty_question_rejected_with_http_400(self) -> None:
        client = TestClient(app)
        resp_cmp = client.post("/api/compare", json={"question": "   ", "graph_hops": 2, "top_k_chunks": 6})
        resp_qry = client.post("/api/query", json={"question": "  ", "mode": "hybrid"})
        resp_stm = client.post("/api/query/stream", json={"question": "   ", "mode": "hybrid"})
        self.assertEqual(resp_cmp.status_code, 400)
        self.assertEqual(resp_qry.status_code, 400)
        self.assertEqual(resp_stm.status_code, 400)

    def test_compare_mode_independent_error_isolation(self) -> None:
        async def _run():
            call_count = 0

            async def fake_chat(messages, model=None, **kwargs):
                nonlocal call_count
                call_count += 1
                user_msg = messages[-1]["content"]
                if "Retrieval Mode: GRAPH" in user_msg:
                    raise RuntimeError("Simulated upstream 429 on graph mode")
                return "Grounded response", "test-model"

            fake_chunk = {
                "chunk": ChunkRecord(
                    chunk_id="dw_c1",
                    doc_id="dw_doc",
                    doc_title="DataWatch Spec",
                    chunk_index=0,
                    text="DataWatch architecture connects FastAPI and drift detection.",
                ),
                "rrf_score": 0.032,
                "dense_score": 0.82,
                "bm25_score": 4.2,
            }
            fake_sub = {
                "seed_ids": ["datawatch"],
                "nodes": [{"id": "datawatch", "name": "DataWatch", "type": "System", "description": "Observability"}],
                "edges": [],
                "paths": [],
                "cypher_used": "",
            }
            fake_stats = {
                "num_chunks": 10,
                "vocab": {"datawatch", "architecture", "fastapi"},
                "stems": {"datawatch", "architectur", "fastapi"},
                "chunk_df": {"datawatch": 2},
                "ubiquitous": set(),
            }

            with (
                patch.object(rag_engine.embedding_service, "embed_query", new_callable=AsyncMock, return_value=np.ones(384, dtype=np.float32)),
                patch.object(rag_engine, "_corpus_grounding_stats", return_value=fake_stats),
                patch.object(rag_engine.vector_store, "search_chunks_hybrid", new_callable=AsyncMock, return_value={"hybrid": [fake_chunk]}),
                patch.object(rag_engine.vector_store, "search_entities", new_callable=AsyncMock, return_value=[("datawatch", 0.82)]),
                patch.object(rag_engine.graph_store, "expand_subgraph", new_callable=AsyncMock, return_value=fake_sub),
                patch.object(rag_engine.llm_client, "chat_complete", side_effect=fake_chat),
            ):
                res = await rag_engine.compare_all_modes("Explain DataWatch architecture")
                self.assertEqual(call_count, 3)
                self.assertNotIn("error", res["results"]["vector"])
                self.assertIn("error", res["results"]["graph"])
                self.assertNotIn("error", res["results"]["hybrid"])

        asyncio.run(_run())

    def test_document_deletion_and_persistence_reload(self) -> None:
        async def _fake_embed_texts(texts):
            rng = np.random.default_rng(42)
            vecs = rng.normal(size=(len(texts), 384)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / np.maximum(norms, 1e-8)

        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                with patch("app.services.vector_store.embedding_service.embed_texts", side_effect=_fake_embed_texts):
                    vs = HybridVectorStore(data_dir=tmp_path)
                    gs = KnowledgeGraphStore(data_dir=tmp_path)

                    await gs.upsert_triples(
                        entities=[
                            {"name": "AlphaEngine", "type": "System", "description": "Core engine"},
                            {"name": "SharedNode", "type": "Concept", "description": "Used by both"},
                        ],
                        relations=[
                            {"source": "AlphaEngine", "target": "SharedNode", "type": "USES", "description": "uses"}
                        ],
                        doc_id="doc_a",
                    )
                    await gs.upsert_triples(
                        entities=[
                            {"name": "BetaUI", "type": "System", "description": "Frontend UI"},
                            {"name": "SharedNode", "type": "Concept", "description": "Used by both"},
                        ],
                        relations=[
                            {"source": "BetaUI", "target": "SharedNode", "type": "CONNECTS_TO", "description": "connects"}
                        ],
                        doc_id="doc_b",
                    )

                    await vs.add_chunks(
                        [ChunkRecord(chunk_id="a1", doc_id="doc_a", doc_title="Alpha.md", chunk_index=0, text="AlphaEngine details", entity_ids=["alphaengine"])],
                        {"doc_id": "doc_a", "title": "Alpha.md"},
                    )
                    await vs.add_chunks(
                        [ChunkRecord(chunk_id="b1", doc_id="doc_b", doc_title="Beta.md", chunk_index=0, text="BetaUI details", entity_ids=["betaui"])],
                        {"doc_id": "doc_b", "title": "Beta.md"},
                    )
                    await vs.upsert_entities(gs.all_entities())

                    self.assertTrue(vs.stats()["integrity_ok"])
                    self.assertEqual(vs.stats()["total_documents"], 2)
                    self.assertEqual(gs.graph.number_of_nodes(), 3)

                    await gs.delete_document("doc_a")
                    await vs.delete_document("doc_a", remaining_entities=gs.all_entities())

                    stats = vs.stats()
                    self.assertTrue(stats["integrity_ok"])
                    self.assertEqual(stats["total_documents"], 1)
                    self.assertEqual(stats["total_chunks"], 1)
                    self.assertEqual(stats["faiss_chunk_vectors"], 1)
                    self.assertEqual(gs.graph.number_of_nodes(), 2)
                    self.assertEqual(stats["faiss_entity_vectors"], 2)
                    self.assertNotIn("alphaengine", gs.graph.nodes)
                    self.assertIn("sharednode", gs.graph.nodes)

                    # Simulate backend restart by reloading from disk
                    vs_reloaded = HybridVectorStore(data_dir=tmp_path)
                    gs_reloaded = KnowledgeGraphStore(data_dir=tmp_path)
                    self.assertTrue(vs_reloaded.stats()["integrity_ok"])
                    self.assertEqual(vs_reloaded.stats()["total_chunks"], 1)
                    self.assertEqual(gs_reloaded.graph.number_of_nodes(), 2)
                    self.assertEqual(gs_reloaded.graph.number_of_edges(), 1)

        asyncio.run(_run())


class OpenRouterFallbackAndParsingTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.services import llm_client as lc_mod

        lc_mod.llm_client.reset_cooldowns()

    def test_key_validation_and_secret_redaction(self) -> None:
        from app.services import llm_client as lc_mod

        with patch.object(Settings, "reload_if_env_changed", return_value=False):
            with patch.object(lc_mod.settings, "openrouter_api_key", "your_openrouter_api_key_here"):
                self.assertFalse(lc_mod.llm_client._is_key_configured())
            with patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-test-secret-12345"):
                self.assertTrue(lc_mod.llm_client._is_key_configured())
                redacted = lc_mod.llm_client._extract_error_detail(
                    401, '{"error":{"message":"Invalid key sk-or-test-secret-12345"}}'
                )
                self.assertNotIn("sk-or-test-secret-12345", redacted)
                self.assertIn("[REDACTED]", redacted)

    def test_auth_error_401_aborts_without_fallback_retry(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        calls = 0

        async def _fake_post(self_client, url, **kwargs):
            nonlocal calls
            calls += 1
            return httpx.Response(401, json={"error": {"message": "User not found"}})

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-fake"),
                patch.object(httpx.AsyncClient, "post", new=_fake_post),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    await lc_mod.llm_client.chat_complete([{"role": "user", "content": "hi"}])
                self.assertIn("HTTP 401", str(ctx.exception))
                self.assertEqual(calls, 1)

        asyncio.run(_run())

    def test_transient_429_falls_back_and_daily_limit_skips_free_chain(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        seq_calls: list[str] = []

        async def _transient_then_ok(self_client, url, **kwargs):
            m = kwargs["json"]["model"]
            seq_calls.append(m)
            if len(seq_calls) == 1:
                return httpx.Response(429, json={"error": {"message": "Provider returned error"}})
            return httpx.Response(200, json={"model": m, "choices": [{"message": {"content": "FALLBACK OK"}}]})

        daily_calls: list[str] = []

        async def _daily_exhausted(self_client, url, **kwargs):
            m = kwargs["json"]["model"]
            daily_calls.append(m)
            return httpx.Response(
                429,
                json={"error": {"message": "Rate limit exceeded: free-models-per-day"}},
            )

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-fake"),
                patch.object(lc_mod.settings, "openrouter_model", "google/gemma-4-26b-a4b-it:free"),
                patch.object(
                    lc_mod.settings,
                    "openrouter_fallback_models",
                    "baidu/ernie-5.5-flash-preview:free,openrouter/free",
                ),
            ):
                with patch.object(httpx.AsyncClient, "post", new=_transient_then_ok):
                    ans, used = await lc_mod.llm_client.chat_complete([{"role": "user", "content": "test"}])
                    self.assertEqual(ans, "FALLBACK OK")
                    self.assertEqual(used, "baidu/ernie-5.5-flash-preview:free")
                    self.assertEqual(len(seq_calls), 2)

                with patch.object(httpx.AsyncClient, "post", new=_daily_exhausted):
                    with self.assertRaises(RuntimeError) as ctx:
                        await lc_mod.llm_client.chat_complete([{"role": "user", "content": "test"}])
                    self.assertIn("free-models-per-day", str(ctx.exception))
                    self.assertEqual(len(daily_calls), 1)

        asyncio.run(_run())

    def test_streaming_handles_midstream_error_and_fallback(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        class _FakeStreamResp:
            def __init__(self, status_code: int, lines: list[str]):
                self.status_code = status_code
                self._lines = lines
                self.headers = httpx.Headers({})

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def aread(self):
                return b'{"error":{"message":"rate limited"}}'

            async def aiter_lines(self):
                for ln in self._lines:
                    yield ln

        attempts = 0

        def _fake_stream(self_client, method, url, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return _FakeStreamResp(200, ['data: {"error":{"message":"Upstream stream aborted"}}'])
            return _FakeStreamResp(
                200,
                [
                    'data: {"model":"baidu/ernie-5.5-flash-preview:free","choices":[{"delta":{"content":"Hello "}}]}',
                    'data: {"model":"baidu/ernie-5.5-flash-preview:free","choices":[{"delta":{"content":"World"}}]}',
                    'data: [DONE]',
                ],
            )

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-fake"),
                patch.object(lc_mod.settings, "openrouter_model", "google/gemma-4-26b-a4b-it:free"),
                patch.object(lc_mod.settings, "openrouter_fallback_models", "baidu/ernie-5.5-flash-preview:free"),
                patch.object(httpx.AsyncClient, "stream", new=_fake_stream),
            ):
                events = [ev async for ev in lc_mod.llm_client.stream_chat([{"role": "user", "content": "hi"}])]
                text = "".join(e["text"] for e in events if e["type"] == "token")
                self.assertEqual(text, "Hello World")
                self.assertEqual(attempts, 2)

        asyncio.run(_run())

    def test_cooldown_skips_429_and_404_models_on_subsequent_calls(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        called_models: list[str] = []

        async def _fake_post(self_client, url, **kwargs):
            m = kwargs["json"]["model"]
            called_models.append(m)
            if m == "model-rate-limited:free":
                return httpx.Response(429, json={"error": {"message": "Rate limited"}})
            if m == "model-dead:free":
                return httpx.Response(404, json={"error": {"message": "Not found"}})
            return httpx.Response(200, json={"model": m, "choices": [{"message": {"content": "OK"}}]})

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-fake"),
                patch.object(lc_mod.settings, "openrouter_model", "model-rate-limited:free"),
                patch.object(lc_mod.settings, "openrouter_fallback_models", "model-dead:free,model-healthy:free"),
                patch.object(httpx.AsyncClient, "post", new=_fake_post),
            ):
                ans1, used1 = await lc_mod.llm_client.chat_complete([{"role": "user", "content": "first"}])
                self.assertEqual(ans1, "OK")
                self.assertEqual(used1, "model-healthy:free")
                self.assertEqual(
                    called_models,
                    ["model-rate-limited:free", "model-dead:free", "model-healthy:free"],
                )

                called_models.clear()
                ans2, used2 = await lc_mod.llm_client.chat_complete([{"role": "user", "content": "second"}])
                self.assertEqual(ans2, "OK")
                self.assertEqual(used2, "model-healthy:free")
                self.assertEqual(called_models, ["model-healthy:free"])

        asyncio.run(_run())

    def test_kg_json_truncation_recovery_and_schema_normalization(self) -> None:
        from app.services.llm_client import _extract_json_block, _normalize_kg_payload

        truncated = (
            '{"entities": [{"name": "Retrieval-Augmented Generation", "type": "System", '
            '"description": "Combines retrieval and generation."}, {"name": "Hallu'
        )
        recovered = _normalize_kg_payload(_extract_json_block(truncated))
        self.assertEqual(len(recovered["entities"]), 1)
        self.assertEqual(recovered["entities"][0]["name"], "Retrieval-Augmented Generation")

        wrapped = (
            '{"knowledge_graph": {"nodes": [{"entity": "Neo4j", "category": "Technology"}], '
            '"edges": [{"from": "KnowledgeMesh", "to": "Neo4j", "predicate": "stores in"}]}}'
        )
        normalized = _normalize_kg_payload(_extract_json_block(wrapped))
        self.assertEqual(len(normalized["entities"]), 1)
        self.assertEqual(normalized["entities"][0]["name"], "Neo4j")
        self.assertEqual(len(normalized["relations"]), 1)
        self.assertEqual(normalized["relations"][0]["relation"], "STORES_IN")

    def test_key_status_is_cached_for_60s(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        get_calls = 0

        async def _fake_get(self_client, url, **kwargs):
            nonlocal get_calls
            get_calls += 1
            return httpx.Response(200, json={"data": {"is_free_tier": True, "limit_remaining": 42}})

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-cache-test"),
                patch.object(httpx.AsyncClient, "get", new=_fake_get),
            ):
                first = await lc_mod.llm_client.get_key_status()
                second = await lc_mod.llm_client.get_key_status()
                self.assertTrue(first["valid"])
                self.assertEqual(second["limit_remaining"], 42)
                self.assertEqual(get_calls, 1)

        asyncio.run(_run())

    def test_upload_parser_supports_md_txt_and_rejects_bad_inputs(self) -> None:
        from app.services.ingestor import parse_uploaded_bytes

        md_txt, md_ext = parse_uploaded_bytes("notes.markdown", "# Title\nContent here.".encode("utf-8-sig"))
        self.assertEqual(md_ext, "md")
        self.assertIn("# Title", md_txt)

        txt_out, txt_ext = parse_uploaded_bytes("spec.txt", b"Plain text body for retrieval.")
        self.assertEqual(txt_ext, "txt")
        self.assertEqual(txt_out, "Plain text body for retrieval.")

        with self.assertRaises(ValueError):
            parse_uploaded_bytes("empty.txt", b"")
        with self.assertRaises(ValueError):
            parse_uploaded_bytes("archive.zip", b"PK\x03\x04dummy")

    def test_delete_nonexistent_document_returns_404(self) -> None:
        client = TestClient(app)
        resp = client.delete("/api/documents/nonexistent_doc_xyz")
        self.assertEqual(resp.status_code, 404)


class SettingsPersistenceAndValidationTests(unittest.TestCase):
    def test_non_secret_persistence_excludes_secrets_and_reloads(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from app.config import Settings

        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = Settings(data_dir=tmpdir, openrouter_api_key="env-secret", neo4j_password="env-neo-password")
            persisted = s1.persist_non_secret_updates({
                "openrouter_model": "google/gemma-4-26b-a4b-it:free",
                "embedding_provider": "local",
                "neo4j_uri": "bolt://127.0.0.1:7687",
                "neo4j_user": "neo4j_custom",
                "openrouter_api_key": "NEW_SECRET_SHOULD_NOT_PERSIST",
                "neo4j_password": "NEW_PASSWORD_SHOULD_NOT_PERSIST",
            })
            self.assertEqual(
                set(persisted),
                {"openrouter_model", "embedding_provider", "neo4j_uri", "neo4j_user"},
            )
            cfg_file = Path(tmpdir) / "runtime_config.json"
            self.assertTrue(cfg_file.exists())
            raw = cfg_file.read_text(encoding="utf-8")
            self.assertNotIn("NEW_SECRET_SHOULD_NOT_PERSIST", raw)
            self.assertNotIn("NEW_PASSWORD_SHOULD_NOT_PERSIST", raw)
            parsed = json.loads(raw)
            self.assertEqual(parsed["neo4j_user"], "neo4j_custom")
            self.assertEqual(parsed["neo4j_uri"], "bolt://127.0.0.1:7687")

            s2 = Settings(data_dir=tmpdir, openrouter_api_key="env-secret", neo4j_password="env-neo-password")
            self.assertEqual(s2.neo4j_user, "neo4j_custom")
            self.assertEqual(s2.neo4j_uri, "bolt://127.0.0.1:7687")
            meta = s2.config_source_metadata()
            self.assertIn("neo4j_user", meta["persisted_fields"])
            self.assertIn("neo4j_uri", meta["persisted_fields"])
            self.assertNotIn("neo4j_password", meta["persisted_fields"])
            self.assertNotIn("openrouter_api_key", meta["persisted_fields"])

    def test_config_endpoint_validation_and_non_secret_persistence(self) -> None:
        from unittest.mock import patch
        from app.config import Settings, settings

        client = TestClient(app)

        bad_provider = client.post("/api/config", json={"embedding_provider": "invalid_provider"})
        self.assertEqual(bad_provider.status_code, 400)

        bad_uri = client.post("/api/config", json={"neo4j_uri": "http://invalid-scheme:7687"})
        self.assertEqual(bad_uri.status_code, 400)

        bad_user = client.post("/api/config", json={"neo4j_user": "   "})
        self.assertEqual(bad_user.status_code, 400)

        orig_model = settings.openrouter_model
        orig_persisted = set(settings._persisted_overrides)
        orig_runtime = set(settings._runtime_overrides)
        try:
            with patch.object(
                Settings,
                "persist_non_secret_updates",
                autospec=True,
                side_effect=lambda _self, payload: [
                    k for k in payload if k in {"openrouter_model", "embedding_provider", "neo4j_uri", "neo4j_user"}
                ],
            ) as mock_persist:
                ok_resp = client.post(
                    "/api/config",
                    json={
                        "openrouter_model": "qwen/qwen3.6-plus:free",
                    },
                )
                self.assertEqual(ok_resp.status_code, 200)
                body = ok_resp.json()
                self.assertEqual(body["status"], "updated")
                self.assertEqual(body["active_model"], "qwen/qwen3.6-plus:free")
                self.assertNotIn("openrouter_api_key", body["persisted_fields"])
                self.assertNotIn("neo4j_password", body["persisted_fields"])
                self.assertEqual(mock_persist.call_count, 1)
                self.assertEqual(
                    mock_persist.call_args[0][1],
                    {"openrouter_model": "qwen/qwen3.6-plus:free"},
                )
        finally:
            settings.openrouter_model = orig_model
            settings._persisted_overrides.clear()
            settings._persisted_overrides.update(orig_persisted)
            settings._runtime_overrides.clear()
            settings._runtime_overrides.update(orig_runtime)


class LocalMirrorCypherTests(unittest.TestCase):
    def _build_sample_graph(self):
        import time
        import networkx as nx
        from app.config import settings
        from app.services.graph_store import KnowledgeGraphStore

        store = KnowledgeGraphStore.__new__(KnowledgeGraphStore)
        store.driver = None
        store.neo4j_connected = False
        store.last_neo4j_error = None
        store._last_neo4j_fail_at = time.monotonic()
        store._last_neo4j_target = (settings.neo4j_uri, settings.neo4j_user)
        store.graph = nx.MultiDiGraph()
        store.graph.add_node(
            "datawatch",
            name="DataWatch",
            type="System",
            description="Zero-trust document monitoring framework",
            doc_ids=["doc1"],
            mentions=5,
        )
        store.graph.add_node(
            "aes_256",
            name="AES-256",
            type="Algorithm",
            description="Symmetric encryption standard",
            doc_ids=["doc1"],
            mentions=2,
        )
        store.graph.add_node(
            "fastapi",
            name="FastAPI",
            type="Framework",
            description="Python API framework",
            doc_ids=["doc1"],
            mentions=3,
        )
        store.graph.add_edge(
            "datawatch",
            "aes_256",
            key="e1",
            type="USES",
            description="DataWatch encrypts payloads with AES-256",
            doc_ids=["doc1"],
            weight=2.0,
        )
        store.graph.add_edge(
            "datawatch",
            "fastapi",
            key="e2",
            type="BUILT_WITH",
            description="DataWatch backend uses FastAPI",
            doc_ids=["doc1"],
            weight=1.0,
        )
        return store

    def test_cypher_where_order_limit_and_count(self) -> None:
        import asyncio

        store = self._build_sample_graph()

        res = asyncio.run(
            store.run_cypher(
                "MATCH (n) WHERE n.type = 'System' OR n.name CONTAINS 'Fast' "
                "RETURN n.name AS name, n.type AS kind, n.degree AS degree ORDER BY n.name ASC LIMIT 5"
            )
        )
        self.assertEqual(res["backend"], "local_mirror")
        self.assertNotIn("error", res)
        self.assertEqual([r["name"] for r in res["rows"]], ["DataWatch", "FastAPI"])
        self.assertEqual(res["rows"][0]["degree"], 2)

        rel_res = asyncio.run(
            store.run_cypher(
                "MATCH (s)-[r]->(t) WHERE type(r) = 'USES' RETURN s.name AS src, type(r) AS rel, t.name AS dst"
            )
        )
        self.assertEqual(rel_res["count"], 1)
        self.assertEqual(rel_res["rows"][0], {"src": "DataWatch", "rel": "USES", "dst": "AES-256"})

        cnt_res = asyncio.run(store.run_cypher("MATCH (n) RETURN count(n) AS total"))
        self.assertEqual(cnt_res["rows"], [{"total": 3}])

    def test_cypher_rejects_mutations_and_variable_length_paths(self) -> None:
        import asyncio

        store = self._build_sample_graph()

        mut_res = asyncio.run(store.run_cypher("MATCH (n) DETACH DELETE n"))
        self.assertIn("error", mut_res)
        self.assertIn("read-only", mut_res["error"].lower())

        var_res = asyncio.run(store.run_cypher("MATCH (a)-[r*1..2]->(b) RETURN a.name, b.name"))
        self.assertIn("error", var_res)


class EvidenceGatingRegressionTests(unittest.TestCase):
    def test_lexical_seed_ignores_stopword_named_entities_and_single_weak_overlaps(self) -> None:
        import networkx as nx

        g = nx.MultiDiGraph()
        g.add_node("are", name="Are", type="Concept", description="Noise verb", doc_ids=["d1"], aliases=[])
        g.add_node("datawatch", name="DataWatch", type="System", description="Data monitoring", doc_ids=["d1"], aliases=[])
        g.add_node("distribution_chart", name="Distribution Chart", type="UI", description="Chart widget", doc_ids=["d1"], aliases=[])
        g.add_node("drift_detection", name="Drift Detection", type="Concept", description="Detects statistical drift", doc_ids=["d1"], aliases=[])

        with patch.object(rag_engine.graph_store, "graph", g):
            seeds = rag_engine._find_lexical_graph_seeds(
                "What are the pricing and Kubernetes Helm chart options for DataWatch?",
                content_tokens=extract_content_tokens("What are the pricing and Kubernetes Helm chart options for DataWatch?"),
                ubiquitous_tokens={"datawatch", "chart"},
            )
            self.assertNotIn("are", seeds)
            self.assertNotIn("distribution_chart", seeds)
            self.assertIn("datawatch", seeds)

            drift_seeds = rag_engine._find_lexical_graph_seeds(
                "How does drift detection work?",
                content_tokens=extract_content_tokens("How does drift detection work?"),
                ubiquitous_tokens={"datawatch"},
            )
            self.assertIn("drift_detection", drift_seeds)

    def test_unanswerable_partially_answerable_and_answerable_across_three_modes(self) -> None:
        # Guard: relies on local persisted DataWatch corpus when populated; always verifies synthetic grounding too.
        if (
            rag_engine.vector_store.chunk_index.ntotal < 5
            or "datawatch" not in rag_engine.vector_store.corpus_token_stats()["vocab"]
        ):
            self.skipTest("Persisted DataWatch corpus not populated in this environment")

        cases = [
            ("Who developed DataWatch?", False, True, True),
            ("How does DataWatch perform statistical drift detection and schema consistency validation?", False, True, True),
            ("How do Data Profiling and Drift Detection interact across layers in DataWatch?", False, True, True),
            ("How does it handle errors?", False, True, False),
            ("What drift metrics does DataWatch compute, and can it export Prometheus histograms?", False, True, True),
            ("Who is Elon Musk?", True, False, False),
            ("What is the best recipe for sourdough pizza dough?", True, False, False),
            ("What is the pricing and Kubernetes Helm chart deployment command for DataWatch Enterprise Cloud?", True, False, False),
            ("What is the pricing for DataWatch?", True, False, False),
            ("What is the Stripe billing webhook and monthly subscription cost for DataWatch?", True, False, False),
        ]

        async def _run():
            for question, expect_insufficient, expect_chunks, expect_graph in cases:
                for mode in ("vector", "graph", "hybrid"):
                    ctx = await rag_engine.retrieve_context(
                        QueryRequest(question=question, mode=mode, graph_hops=2, top_k_chunks=6)
                    )
                    self.assertEqual(
                        ctx.get("insufficient_evidence", False),
                        expect_insufficient,
                        f"Mismatch insufficient_evidence for q={question!r} mode={mode}: {ctx}",
                    )
                    if expect_insufficient:
                        self.assertEqual(ctx["chunks"], [], f"Expected 0 chunks on {question!r} ({mode})")
                        self.assertEqual(ctx["subgraph"]["nodes"], [], f"Expected 0 nodes on {question!r} ({mode})")
                        self.assertEqual(ctx["subgraph"]["edges"], [], f"Expected 0 edges on {question!r} ({mode})")
                        self.assertEqual(ctx["subgraph"]["paths"], [], f"Expected 0 paths on {question!r} ({mode})")
                    else:
                        if mode in ("vector", "hybrid") and expect_chunks:
                            self.assertGreater(len(ctx["chunks"]), 0, f"Expected chunks on {question!r} ({mode})")
                        if mode == "hybrid" and expect_graph:
                            self.assertGreater(len(ctx["subgraph"]["nodes"]), 0, f"Expected graph nodes on {question!r} ({mode})")

        asyncio.run(_run())


class RetrievalAndOptimizationRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.services import llm_client as lc_mod

        lc_mod.llm_client.reset_cooldowns()

    def test_non_streaming_429_switches_immediately_without_sleep_and_logs_metrics(self) -> None:
        from app.services import llm_client as lc_mod
        import httpx

        calls: list[str] = []

        async def _fake_post(self_client, url, **kwargs):
            m = kwargs["json"]["model"]
            calls.append(m)
            if m == "model-a:free":
                return httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"message": "Rate limited"}})
            return httpx.Response(
                200,
                json={
                    "model": m,
                    "choices": [{"message": {"content": "Model B answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 35},
                },
            )

        async def _run():
            with (
                patch.object(Settings, "reload_if_env_changed", return_value=False),
                patch.object(lc_mod.settings, "openrouter_api_key", "sk-or-fake"),
                patch.object(lc_mod.settings, "openrouter_model", "model-a:free"),
                patch.object(lc_mod.settings, "openrouter_fallback_models", "model-b:free"),
                patch.object(lc_mod.settings, "openrouter_rate_limit_cooldown_seconds", 600),
                patch.object(lc_mod.asyncio, "sleep", new_callable=AsyncMock) as mock_sleep,
                patch.object(httpx.AsyncClient, "post", new=_fake_post),
                self.assertLogs("app.services.llm_client", level="INFO") as cm,
            ):
                ans, used = await lc_mod.llm_client.chat_complete(
                    [{"role": "user", "content": "hi"}], purpose="kg_extraction"
                )
                self.assertEqual(ans, "Model B answer")
                self.assertEqual(used, "model-b:free")
                self.assertEqual(calls, ["model-a:free", "model-b:free"])
                mock_sleep.assert_not_called()
                joined_logs = "\n".join(cm.output)
                self.assertIn("LLM completed model=model-b:free purpose=kg_extraction", joined_logs)
                self.assertIn("prompt_tokens=120 completion_tokens=35 fallback_count=1", joined_logs)
                # Verify 600s cooldown keeps model-a skipped on next call
                calls.clear()
                await lc_mod.llm_client.chat_complete([{"role": "user", "content": "hi2"}])
                self.assertEqual(calls, ["model-b:free"])

        asyncio.run(_run())

    def test_normalize_text_strips_superscripts_before_nfkc(self) -> None:
        from app.services.query_router import extract_focus_tokens, normalize_text

        line = "Kuldeep Wayadande¹, Shourya Panchariya², Sai Parab⁴, *Sanskar Nalegaonkar⁶"
        norm = normalize_text(line)
        self.assertNotIn("4", norm)
        self.assertNotIn("6", norm)
        self.assertIn("Sai Parab", norm)
        self.assertIn("Sanskar Nalegaonkar", norm)

        toks = _tokenize(line + " ¹²³⁴⁵⁶⁷Department")
        self.assertIn("sai", toks)
        self.assertIn("parab", toks)
        self.assertIn("department", toks)
        self.assertNotIn("parab4", toks)
        self.assertEqual(extract_focus_tokens("who is sai parab"), {"sai", "parab"})

    def test_author_superscript_chunk_metadata_intent_and_author_kg_nodes(self) -> None:
        from docx import Document as DocxDocument
        import io
        from app.services import ingestor

        doc = DocxDocument()
        doc.add_paragraph("DocuMind: A Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Management")
        doc.add_paragraph("Kuldeep Wayadande¹, Shourya Panchariya², Om Nallawar³, Sai Parab⁴, Vedant Narkhede⁵, *Sanskar Nalegaonkar⁶")
        doc.add_paragraph("¹²³⁴⁵⁶⁷Department of Information Technology, Vishwakarma Institute of Technology, Pune, India sanskar.nalegaonkar24@vit.edu*")
        doc.add_paragraph("Abstract. Enterprise organizations store vast amounts of unstructured knowledge in PDFs and manuals. This paper presents DocuMind.")
        for i in range(12):
            doc.add_paragraph(
                f"Section {i+1}. Technical details on retrieval, dense embeddings, HNSW indexing, "
                f"and comparative evaluation with Paper Title column references across enterprise benchmarks ({i+1})."
            )
        buf = io.BytesIO()
        doc.save(buf)
        raw = buf.getvalue()

        def fake_embed_batch(texts: list[str]) -> np.ndarray:
            arr = np.zeros((len(texts), 384), dtype=np.float32)
            for idx, text in enumerate(texts):
                low = text.lower()
                arr[idx, idx % 12] = 0.5
                if "title" in low or "table" in low:
                    arr[idx, 20] = 2.0
                if "documind" in low:
                    arr[idx, 21] = 1.0
                arr[idx] /= np.linalg.norm(arr[idx])
            return arr

        async def fake_embed_async(texts: list[str]) -> np.ndarray:
            return fake_embed_batch(texts)

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                gs = KnowledgeGraphStore(data_dir=tmp)
                vs = HybridVectorStore(data_dir=tmp)
                with (
                    patch("app.services.vector_store.embedding_service.embed_texts", new=fake_embed_async),
                    patch.object(ingestor, "graph_store", gs),
                    patch.object(ingestor, "vector_store", vs),
                    patch.object(rag_engine, "graph_store", gs),
                    patch.object(rag_engine, "vector_store", vs),
                    patch.object(rag_engine.embedding_service, "embed_query", new=AsyncMock(return_value=fake_embed_batch(["who is sai parab"])[0])),
                ):
                    text, ext, meta = ingestor.parse_uploaded_with_metadata("Final Research paper.docx", raw)
                    self.assertEqual(ext, "docx")
                    self.assertEqual(
                        meta["extracted_title"],
                        "DocuMind: A Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Management",
                    )
                    self.assertIn("Sai Parab", meta["authors"])
                    self.assertIn("Sanskar Nalegaonkar", meta["authors"])
                    self.assertTrue(meta["affiliations"])

                    await ingestor.ingest_document(
                        title="Final Research paper.docx",
                        text=text,
                        source_type=ext,
                        extract_with_llm=False,
                        doc_metadata=meta,
                    )
                    self.assertTrue(
                        vs.chunks[0].text.startswith(
                            "[Document: DocuMind: A Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Management | File: Final Research paper.docx]"
                        )
                    )
                    # Deterministic Author/Paper/Affiliation nodes in KG without LLM
                    self.assertIn("sai_parab", gs.graph.nodes)
                    self.assertIn("sanskar_nalegaonkar", gs.graph.nodes)
                    self.assertEqual(gs.graph.nodes["sai_parab"]["type"], "Person")
                    authored_edges = [
                        d for _, _, d in gs.graph.out_edges("sai_parab", data=True) if d.get("type") == "AUTHORED"
                    ]
                    self.assertEqual(len(authored_edges), 1)
                    aff_edges = [
                        d for _, _, d in gs.graph.out_edges("sai_parab", data=True) if d.get("type") == "AFFILIATED_WITH"
                    ]
                    self.assertGreaterEqual(len(aff_edges), 1)

                    # Problem 6: "who is sai parab" finds chunk 0 in vector & hybrid modes despite low dense score
                    for m in ("vector", "hybrid"):
                        ctx_sai = await rag_engine.retrieve_context(QueryRequest(question="who is sai parab", mode=m))
                        self.assertFalse(ctx_sai["insufficient_evidence"])
                        self.assertGreater(len(ctx_sai["chunks"]), 0)
                        self.assertIn("Sai Parab", ctx_sai["chunks"][0]["text"])

                    # Problem 7: metadata intent returns stored title + lead chunks
                    self.assertEqual(classify_query("What is the title of research paper").intent, "metadata_question")
                    ctx_title = await rag_engine.retrieve_context(
                        QueryRequest(question="What is the title of research paper", mode="hybrid")
                    )
                    self.assertFalse(ctx_title["insufficient_evidence"])
                    self.assertEqual(
                        ctx_title["doc_metadata"][0]["extracted_title"],
                        "DocuMind: A Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Management",
                    )
                    self.assertEqual(ctx_title["chunks"][0]["chunk_index"], 0)

                    # Problem 9: strict focus-token graph seeding returns only Sanskar & direct paper/institution, not random concepts
                    ctx_sanskar = await rag_engine.retrieve_context(
                        QueryRequest(question="is Sanskar Nalegaonkar mentioned in the paper", mode="hybrid", graph_hops=2)
                    )
                    node_names = {n["name"] for n in ctx_sanskar["subgraph"]["nodes"]}
                    self.assertIn("Sanskar Nalegaonkar", node_names)
                    self.assertLessEqual(len(node_names), 4)

                    # Problem 9: unmatched entity query returns 0 graph nodes
                    ctx_none = await rag_engine.retrieve_context(
                        QueryRequest(question="who is UnknownPersonXYZ", mode="hybrid")
                    )
                    self.assertEqual(ctx_none["subgraph"]["nodes"], [])

        asyncio.run(_run())

    def test_empty_retrieval_skips_llm_across_all_paths_and_concise_prompt(self) -> None:
        async def _run():
            fake_stats = {
                "num_chunks": 20,
                "vocab": {"documind", "rag"},
                "stems": {"documind", "rag"},
                "chunk_df": {"documind": 5},
                "ubiquitous": set(),
            }
            with (
                patch.object(rag_engine.embedding_service, "embed_query", new_callable=AsyncMock, return_value=np.ones(384, dtype=np.float32)),
                patch.object(rag_engine, "_corpus_grounding_stats", return_value=fake_stats),
                patch.object(rag_engine.vector_store, "search_chunks_hybrid", new_callable=AsyncMock, return_value={"hybrid": []}),
                patch.object(rag_engine.vector_store, "search_entities", new_callable=AsyncMock, return_value=[]),
                patch.object(rag_engine.llm_client, "chat_complete", new_callable=AsyncMock) as mock_chat,
                patch.object(rag_engine.llm_client, "stream_chat") as mock_stream,
            ):
                single = await rag_engine.run_mode_once(QueryRequest(question="What is the pricing for DataWatch?", mode="hybrid"))
                self.assertTrue(single["insufficient_evidence"])
                self.assertFalse(single["llm_called"])
                self.assertEqual(single["answer"], rag_engine._NO_EVIDENCE_REPLY)

                cmp_res = await rag_engine.compare_all_modes("Who developed DataWatch?")
                self.assertTrue(cmp_res["insufficient_evidence"])
                for m in ("vector", "graph", "hybrid"):
                    self.assertFalse(cmp_res["results"][m]["llm_called"])
                    self.assertEqual(cmp_res["results"][m]["answer"], rag_engine._NO_EVIDENCE_REPLY)

                events = [
                    json.loads(ev)
                    async for ev in rag_engine.stream_graphrag_answer(
                        QueryRequest(question="What is the pricing for DataWatch?", mode="hybrid")
                    )
                ]
                done_ev = [e for e in events if e["type"] == "done"][-1]
                self.assertFalse(done_ev["llm_called"])
                mock_chat.assert_not_called()
                mock_stream.assert_not_called()

            # Problem 11: concise prompt for metadata/simple factual vs full template for explanation
            meta_route = classify_query("What is the title of research paper")
            concise_msgs = rag_engine._build_rag_prompt(
                "What is the title of research paper",
                chunks=[],
                subgraph={"nodes": [], "edges": [], "paths": []},
                mode="hybrid",
                route=meta_route,
                doc_metadata=[{"extracted_title": "DocuMind", "filename": "paper.pdf"}],
            )
            self.assertIn("short, precise answer", concise_msgs[0]["content"])
            self.assertNotIn("### Relationships / Dependencies", concise_msgs[0]["content"])

            tech_route = classify_query("Explain how DocuMind optimizes retrieval latency")
            full_msgs = rag_engine._build_rag_prompt(
                "Explain how DocuMind optimizes retrieval latency",
                chunks=[{"chunk": ChunkRecord(chunk_id="c1", doc_id="d1", doc_title="Doc", chunk_index=0, text="DocuMind uses HNSW"), "rrf_score": 0.03, "dense_score": 0.8}],
                subgraph={"nodes": [], "edges": [], "paths": []},
                mode="hybrid",
                route=tech_route,
            )
            self.assertIn("### Explanation", full_msgs[0]["content"])
            self.assertIn("### Relationships / Dependencies", full_msgs[0]["content"])

        asyncio.run(_run())

    def test_pdf_metadata_extraction_with_largest_font_and_wrapped_authors(self) -> None:
        import pymupdf
        from app.services import ingestor

        pdf_doc = pymupdf.open()
        page = pdf_doc.new_page()
        page.insert_text((72, 80), "DocuMind: A Retrieval-Augmented Generation (RAG) System for", fontsize=15)
        page.insert_text((72, 100), "Enterprise Knowledge Management", fontsize=15)
        page.insert_text((72, 135), "Kuldeep Wayadande\u00b9, Sai Parab\u2074, Vedant", fontsize=10)
        page.insert_text((72, 150), "Narkhede\u2075, *Sanskar Nalegaonkar\u2076", fontsize=10)
        page.insert_text((72, 175), "\u00b9\u2074\u2075\u2076Department of Information Technology, Vishwakarma Institute of Technology, Pune, India", fontsize=9)
        page.insert_text((72, 200), "Abstract. Enterprise organizations store vast amounts of unstructured knowledge.", fontsize=9)
        raw_pdf = pdf_doc.tobytes()

        text, ext, meta = ingestor.parse_uploaded_with_metadata("paper.pdf", raw_pdf)
        self.assertEqual(ext, "pdf")
        self.assertIn("DocuMind", text)
        self.assertEqual(
            meta["extracted_title"],
            "DocuMind: A Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Management",
        )
        self.assertEqual(
            meta["authors"],
            ["Kuldeep Wayadande", "Sai Parab", "Vedant Narkhede", "Sanskar Nalegaonkar"],
        )
        self.assertTrue(any("Vishwakarma Institute of Technology" in a for a in meta["affiliations"]))


if __name__ == "__main__":
    unittest.main()
