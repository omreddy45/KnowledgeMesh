from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from app.config import ROOT_DIR, settings
from app.models import (
    ConfigUpdateRequest,
    CypherRequest,
    IngestTextRequest,
    IngestUrlRequest,
    QueryRequest,
    SearchDebugRequest,
)
from app.services.demo_corpus import DEMO_PRESETS
from app.services.embeddings import embedding_service
from app.services.graph_store import graph_store
from app.services.ingestor import fetch_url_text, ingest_document, parse_uploaded_bytes, parse_uploaded_with_metadata
from app.services.llm_client import MODEL_PROFILES, llm_client
from app.services.rag_engine import compare_all_modes, retrieve_context, stream_graphrag_answer
from app.services.vector_store import vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await graph_store.connect_neo4j()
    asyncio.create_task(embedding_service.warmup())
    yield
    await graph_store.close()


app = FastAPI(
    title="KnowledgeMesh — Knowledge Graph + RAG Technical Intelligence System",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "KnowledgeMesh Technical Intelligence API"}


@app.get("/api/status")
async def get_status() -> Dict[str, Any]:
    await graph_store.ensure_neo4j()
    key_info = await llm_client.get_key_status()
    return {
        "neo4j": {
            "connected": graph_store.neo4j_connected,
            "uri": settings.neo4j_uri,
            "user": settings.neo4j_user,
            "backend": "neo4j" if graph_store.neo4j_connected else "local_mirror",
            "error": graph_store.last_neo4j_error,
        },
        "vector_store": vector_store.stats(),
        "embedding": embedding_service.status(),
        "graph_stats": {
            "nodes": graph_store.graph.number_of_nodes(),
            "edges": graph_store.graph.number_of_edges(),
        },
        "llm": {
            "active_model": settings.openrouter_model,
            "fallback_models": settings.fallback_model_list,
            "model_profiles": MODEL_PROFILES,
            "openrouter_key": key_info,
        },
        "config_meta": settings.config_source_metadata(),
    }


@app.get("/api/graph")
async def get_graph(limit: int = 250):
    return graph_store.get_snapshot(limit_nodes=limit)


@app.get("/api/graph/node/{node_id}")
async def get_node_details(node_id: str) -> Dict[str, Any]:
    if node_id not in graph_store.graph:
        raise HTTPException(status_code=404, detail="Node not found")
    attrs = graph_store.graph.nodes[node_id]
    subgraph = await graph_store.expand_subgraph([node_id], hops=1, max_nodes=25, max_edges=40)
    linked_chunks = [
        c.model_dump()
        for c in vector_store.chunks
        if node_id in c.entity_ids or str(attrs.get("name", "")).lower() in c.text.lower()
    ][:8]
    return {
        "node": {"id": node_id, **attrs, "degree": graph_store.graph.degree(node_id)},
        "neighborhood": subgraph,
        "linked_chunks": linked_chunks,
    }


@app.get("/api/documents")
async def list_documents():
    return {"documents": vector_store.get_documents()}


@app.post("/api/ingest/text")
async def ingest_text_endpoint(req: IngestTextRequest) -> Dict[str, Any]:
    try:
        res = await ingest_document(
            title=req.title,
            text=req.text,
            source_type="text",
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            extract_with_llm=req.extract_with_llm,
        )
        return {"status": "ingested", "document": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ingest/file")
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    chunk_size: int = Form(650),
    chunk_overlap: int = Form(100),
    extract_with_llm: bool = Form(True),
) -> Dict[str, Any]:
    try:
        raw = await file.read()
        if len(raw) > 25 * 1024 * 1024:
            raise ValueError("Uploaded file exceeds 25 MB limit.")
        text, ext, doc_meta = parse_uploaded_with_metadata(file.filename or "upload.txt", raw)
        if len(text.strip()) < 20:
            raise ValueError("Extracted file text is too short or empty.")
        res = await ingest_document(
            title=file.filename or "Uploaded Document",
            text=text,
            source_type=ext,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            extract_with_llm=extract_with_llm,
            doc_metadata=doc_meta,
        )
        return {"status": "ingested", "document": res}
    except Exception as exc:
        logger.exception("File ingestion failed for '%s': %s", file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ingest/url")
async def ingest_url_endpoint(req: IngestUrlRequest) -> Dict[str, Any]:
    try:
        title, text = await fetch_url_text(req.url)
        res = await ingest_document(
            title=req.title or title,
            text=text,
            source_type="url",
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            extract_with_llm=req.extract_with_llm,
        )
        return {"status": "ingested", "document": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/demo/presets")
async def list_demo_presets() -> Dict[str, Any]:
    return {
        "presets": [
            {
                "id": p["id"],
                "title": p["title"],
                "description": p["description"],
                "doc_count": len(p["docs"]),
            }
            for p in DEMO_PRESETS.values()
        ]
    }


@app.post("/api/demo/load/{preset_id}")
async def load_demo_preset(preset_id: str, use_llm: bool = False) -> Dict[str, Any]:
    preset = DEMO_PRESETS.get(preset_id)
    if not preset:
        raise HTTPException(status_code=404, detail="Unknown demo preset")
    results = []
    for doc in preset["docs"]:
        res = await ingest_document(
            title=doc["title"],
            text=doc["text"],
            source_type="demo",
            extract_with_llm=use_llm,
            precomputed_graph=None if use_llm else doc["graph"],
        )
        results.append(res)
    return {"status": "loaded", "preset": preset_id, "documents": results}


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> Dict[str, Any]:
    exists = doc_id in vector_store.documents or any(c.doc_id == doc_id for c in vector_store.chunks)
    if not exists:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    await graph_store.delete_document(doc_id)
    await vector_store.delete_document(doc_id, remaining_entities=graph_store.all_entities())
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/reset")
async def reset_workspace() -> Dict[str, Any]:
    await vector_store.clear()
    await graph_store.clear()
    return {"status": "cleared"}


@app.post("/api/query")
async def query_graphrag(req: QueryRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        ctx = await retrieve_context(req)
        route = ctx["route"]
        if route.skip_retrieval:
            return {
                "answer": route.direct_reply
                or "Hello! Ask a question about your indexed documents whenever you're ready.",
                "model": "query-router",
                "intent": route.intent,
                "retrieval_skipped": True,
                "retrieval_ms": 0.0,
                "chunks": [],
                "subgraph": ctx["subgraph"],
            }

        from app.services.rag_engine import _build_rag_prompt

        messages = _build_rag_prompt(req.question, ctx["raw_chunks"], ctx["subgraph"], req.mode, route=route)
        answer, model_used = await llm_client.chat_complete(messages, model=req.model)
        return {
            "answer": answer,
            "model": model_used,
            "intent": route.intent,
            "retrieval_skipped": False,
            "retrieval_ms": ctx["retrieval_ms"],
            "chunks": ctx["chunks"],
            "subgraph": ctx["subgraph"],
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Query failed for mode=%s", req.mode)
        raise HTTPException(status_code=500, detail=f"Query execution failed: {exc}") from exc


@app.post("/api/query/stream")
async def query_graphrag_stream(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    async def event_gen():
        async for payload in stream_graphrag_answer(req):
            yield {"data": payload}

    return EventSourceResponse(event_gen())


@app.post("/api/compare")
async def compare_modes_endpoint(req: QueryRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    logger.info("Compare retrieval started: question_len=%d hops=%d", len(req.question), req.graph_hops)
    try:
        res = await compare_all_modes(
            question=req.question,
            graph_hops=req.graph_hops,
            top_k_chunks=req.top_k_chunks,
            model=req.model,
        )
        logger.info("Compare retrieval finished: intent=%s", res.get("intent", "unknown"))
        return res
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Compare endpoint failed")
        raise HTTPException(status_code=500, detail=f"Compare retrieval failed: {exc}") from exc


@app.post("/api/search/debug")
async def search_debug(req: SearchDebugRequest) -> Dict[str, Any]:
    q_vec = await embedding_service.embed_query(req.query)
    results = await vector_store.search_chunks_hybrid(req.query, q_vec, top_k=req.top_k)
    entity_hits = await vector_store.search_entities(q_vec, top_k=req.top_k)

    def _fmt_item(chunk, score_dict):
        return {
            "chunk_id": chunk.chunk_id,
            "doc_title": chunk.doc_title,
            "text": chunk.text,
            **score_dict,
        }

    return {
        "hybrid": [
            _fmt_item(i["chunk"], {"rrf_score": i["rrf_score"], "dense_score": i["dense_score"], "bm25_score": i["bm25_score"]})
            for i in results["hybrid"]
        ],
        "dense": [_fmt_item(i["chunk"], {"score": i["score"]}) for i in results["dense"]],
        "bm25": [_fmt_item(i["chunk"], {"score": i["score"]}) for i in results["bm25"]],
        "entities": [
            {
                "id": eid,
                "name": graph_store.graph.nodes[eid].get("name", eid) if eid in graph_store.graph else eid,
                "type": graph_store.graph.nodes[eid].get("type", "Concept") if eid in graph_store.graph else "Concept",
                "score": round(sc, 4),
            }
            for eid, sc in entity_hits
        ],
    }


@app.post("/api/cypher")
async def execute_cypher(req: CypherRequest) -> Dict[str, Any]:
    return await graph_store.run_cypher(req.query, req.params)


@app.post("/api/neo4j/sync")
async def sync_neo4j() -> Dict[str, Any]:
    return await graph_store.sync_local_to_neo4j()


@app.post("/api/config")
async def update_config(req: ConfigUpdateRequest) -> Dict[str, Any]:
    safe_updates: Dict[str, str] = {}
    warnings: list[str] = []

    if req.openrouter_model is not None:
        cleaned_model = req.openrouter_model.strip()
        if not cleaned_model or len(cleaned_model) > 120:
            raise HTTPException(status_code=400, detail="Invalid OpenRouter model identifier.")
        settings.openrouter_model = cleaned_model
        settings.mark_override("openrouter_model")
        safe_updates["openrouter_model"] = cleaned_model

    if req.embedding_provider is not None:
        if req.embedding_provider not in ("local", "openrouter"):
            raise HTTPException(
                status_code=400,
                detail="embedding_provider must be 'local' or 'openrouter'.",
            )
        if req.embedding_provider != settings.embedding_provider and (
            vector_store.chunk_index.ntotal > 0 or vector_store.entity_index.ntotal > 0
        ):
            warnings.append(
                f"Existing FAISS indexes hold {vector_store.dim}d vectors; switching embedding provider may fail if new model dimensions differ."
            )
        settings.embedding_provider = req.embedding_provider
        settings.mark_override("embedding_provider")
        safe_updates["embedding_provider"] = req.embedding_provider

    neo4j_reconnected = None
    if req.neo4j_uri is not None:
        cleaned_uri = req.neo4j_uri.strip()
        allowed_schemes = ("bolt://", "bolt+s://", "bolt+ssc://", "neo4j://", "neo4j+s://", "neo4j+ssc://")
        if not cleaned_uri or not cleaned_uri.startswith(allowed_schemes):
            raise HTTPException(
                status_code=400,
                detail="Invalid Neo4j URI. Expected bolt://, bolt+s://, neo4j://, or neo4j+s://.",
            )
        settings.neo4j_uri = cleaned_uri
        settings.mark_override("neo4j_uri")
        safe_updates["neo4j_uri"] = cleaned_uri

    if req.neo4j_user is not None:
        cleaned_user = req.neo4j_user.strip()
        if not cleaned_user:
            raise HTTPException(status_code=400, detail="Neo4j username cannot be empty.")
        settings.neo4j_user = cleaned_user
        settings.mark_override("neo4j_user")
        safe_updates["neo4j_user"] = cleaned_user

    if req.neo4j_password is not None and req.neo4j_password != "":
        # Keep secrets strictly session-only in memory; never persisted to runtime_config.json
        settings.neo4j_password = req.neo4j_password
        settings.mark_override("neo4j_password")

    if any(x is not None for x in (req.neo4j_uri, req.neo4j_user, req.neo4j_password)):
        settings.neo4j_database = None
        neo4j_reconnected = await graph_store.connect_neo4j()

    if safe_updates:
        settings.persist_non_secret_updates(safe_updates)

    meta = settings.config_source_metadata()
    return {
        "status": "updated",
        "active_model": settings.openrouter_model,
        "embedding_provider": settings.embedding_provider,
        "neo4j_connected": graph_store.neo4j_connected if neo4j_reconnected is None else neo4j_reconnected,
        "neo4j_error": graph_store.last_neo4j_error,
        "persisted_fields": meta["persisted_fields"],
        "runtime_only_fields": meta["runtime_only_fields"],
        "warning": " ".join(warnings) if warnings else None,
    }


DIST_DIR = ROOT_DIR / "frontend" / "dist"
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "KnowledgeMesh API running. Start Vite dev server or build frontend/dist."}
