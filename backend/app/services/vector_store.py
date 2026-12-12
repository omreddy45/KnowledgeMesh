from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.models import ChunkRecord
from app.services.embeddings import embedding_service
from app.services.query_router import QUERY_STOPWORDS, normalize_text, stem_token

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return [t for t in re.findall(r"[a-z0-9_]+", norm.lower()) if t not in QUERY_STOPWORDS and len(t) >= 2]


class HybridVectorStore:
    """
    Dual-tier FAISS + BM25 Vector & Lexical Index:
    1. Chunk FAISS IndexFlatIP (cosine similarity over L2-normalized embeddings)
    2. Entity FAISS IndexFlatIP (semantic entity linking from query -> graph nodes)
    3. BM25Okapi lexical index over chunks
    4. Reciprocal Rank Fusion (RRF) combining dense + lexical scores
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.base_dir = (data_dir or settings.data_path) / "vector_store"
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.chunk_index_path = self.base_dir / "chunks.faiss"
        self.entity_index_path = self.base_dir / "entities.faiss"
        self.meta_path = self.base_dir / "metadata.json"

        self.dim: int = embedding_service.dimension
        self.chunk_index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self.entity_index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)

        self.chunks: List[ChunkRecord] = []
        self.entity_ids: List[str] = []
        self.entity_texts: List[str] = []
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.bm25: Optional[BM25Okapi] = None
        self._vocab_cache_sig: Optional[Tuple[int, int]] = None
        self._vocab_cache: Optional[Dict[str, Any]] = None
        self._lock = asyncio.Lock()

        self._load()

    def corpus_token_stats(self) -> Dict[str, Any]:
        """Cached corpus token vocabulary, stem set, and chunk document frequencies."""
        sig = (len(self.chunks), len(self.entity_ids))
        if self._vocab_cache is not None and self._vocab_cache_sig == sig:
            return self._vocab_cache

        chunk_df: Dict[str, int] = {}
        vocab: set[str] = set()
        stems: set[str] = set()

        for c in self.chunks:
            toks = set(_tokenize(f"{c.doc_title} {c.text}"))
            for t in toks:
                vocab.add(t)
                stems.add(stem_token(t))
                chunk_df[t] = chunk_df.get(t, 0) + 1

        for etext in self.entity_texts:
            for t in _tokenize(etext):
                vocab.add(t)
                stems.add(stem_token(t))

        n_chunks = len(self.chunks)
        ubiquitous = {
            tok for tok, df in chunk_df.items()
            if n_chunks >= 10 and (df / n_chunks) > 0.35
        }
        stats = {
            "num_chunks": n_chunks,
            "vocab": vocab,
            "stems": stems,
            "chunk_df": chunk_df,
            "ubiquitous": ubiquitous,
        }
        self._vocab_cache_sig = sig
        self._vocab_cache = stats
        return stats

    def _rebuild_bm25(self) -> None:
        if not self.chunks:
            self.bm25 = None
            return
        corpus = [_tokenize(f"{c.doc_title} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)

    def _ensure_index_dim(self, dim: int) -> None:
        if dim != self.dim:
            if self.chunk_index.ntotal > 0 or self.entity_index.ntotal > 0:
                raise ValueError(
                    f"Embedding dimension mismatch: existing FAISS index uses {self.dim}d, got {dim}d."
                )
            self.dim = dim
            self.chunk_index = faiss.IndexFlatIP(dim)
            self.entity_index = faiss.IndexFlatIP(dim)

    def save(self) -> None:
        faiss.write_index(self.chunk_index, str(self.chunk_index_path))
        faiss.write_index(self.entity_index, str(self.entity_index_path))
        payload = {
            "dim": self.dim,
            "chunks": [c.model_dump() for c in self.chunks],
            "entity_ids": self.entity_ids,
            "entity_texts": self.entity_texts,
            "documents": self.documents,
        }
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if not self.meta_path.exists():
            return
        try:
            payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.dim = int(payload.get("dim", 384))
            self.chunks = [ChunkRecord(**c) for c in payload.get("chunks", [])]
            self.entity_ids = list(payload.get("entity_ids", []))
            self.entity_texts = list(payload.get("entity_texts", []))
            self.documents = dict(payload.get("documents", {}))

            if self.chunk_index_path.exists():
                self.chunk_index = faiss.read_index(str(self.chunk_index_path))
            else:
                self.chunk_index = faiss.IndexFlatIP(self.dim)

            if self.entity_index_path.exists():
                self.entity_index = faiss.read_index(str(self.entity_index_path))
            else:
                self.entity_index = faiss.IndexFlatIP(self.dim)

            if self.chunk_index.ntotal != len(self.chunks):
                logger.warning(
                    "FAISS chunk index mismatch on load: index.ntotal=%d vs metadata chunks=%d",
                    self.chunk_index.ntotal,
                    len(self.chunks),
                )
            if self.entity_index.ntotal != len(self.entity_ids):
                logger.warning(
                    "FAISS entity index mismatch on load: index.ntotal=%d vs metadata entity_ids=%d",
                    self.entity_index.ntotal,
                    len(self.entity_ids),
                )

            self._rebuild_bm25()
            logger.info(
                "Loaded FAISS store: %d chunks, %d entities, dim=%d",
                self.chunk_index.ntotal,
                self.entity_index.ntotal,
                self.dim,
            )
        except Exception as exc:
            logger.error("Failed loading FAISS store (%s); starting fresh", exc)

    async def _embed_batched(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        parts: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vecs = await embedding_service.embed_texts(batch)
            parts.append(vecs)
        if not parts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(parts).astype(np.float32)

    async def add_chunks(self, new_chunks: List[ChunkRecord], doc_meta: Dict[str, Any]) -> None:
        if not new_chunks:
            raise ValueError("Cannot index a document with zero chunks.")

        doc_id = doc_meta["doc_id"]
        texts = [f"{c.doc_title}\n{c.text}" for c in new_chunks]

        # Generate and validate embeddings BEFORE mutating indexes or metadata
        vecs = await self._embed_batched(texts)
        if vecs.ndim != 2 or vecs.shape[0] != len(new_chunks):
            raise RuntimeError(f"Embedding count mismatch: expected {len(new_chunks)}, got {vecs.shape}")

        async with self._lock:
            self._ensure_index_dim(int(vecs.shape[1]))

            # Deduplicate if re-ingesting the same doc_id
            if doc_id in self.documents or any(c.doc_id == doc_id for c in self.chunks):
                logger.info("Re-indexing existing doc_id=%s; replacing prior chunks", doc_id)
                remaining = [c for c in self.chunks if c.doc_id != doc_id]
                await self._rebuild_chunks_locked(remaining)

            before_total = self.chunk_index.ntotal
            self.chunk_index.add(vecs)
            if self.chunk_index.ntotal != before_total + len(new_chunks):
                raise RuntimeError("FAISS chunk_index insertion count verification failed.")

            self.chunks.extend(new_chunks)
            self.documents[doc_id] = doc_meta
            self._vocab_cache = None
            self._vocab_cache_sig = None
            self._rebuild_bm25()
            self.save()

    async def update_document_entities(
        self,
        doc_id: str,
        chunk_entity_map: Dict[str, List[str]],
        meta_updates: Dict[str, Any],
    ) -> None:
        async with self._lock:
            for c in self.chunks:
                if c.doc_id == doc_id and c.chunk_id in chunk_entity_map:
                    c.entity_ids = chunk_entity_map[c.chunk_id]
            if doc_id in self.documents:
                self.documents[doc_id] = {**self.documents[doc_id], **meta_updates}
            self.save()

    async def upsert_entities(self, entities: List[Dict[str, str]]) -> None:
        """Index canonical entities into the dedicated Entity FAISS index."""
        if not entities:
            return

        async with self._lock:
            existing = {eid: idx for idx, eid in enumerate(self.entity_ids)}
            to_embed_ids: List[str] = []
            to_embed_texts: List[str] = []
            updated_existing = False

            for ent in entities:
                eid = ent["id"]
                if eid in to_embed_ids:
                    continue
                text = f"{ent['name']} ({ent.get('type', 'Concept')}): {ent.get('description', '')}"
                if eid in existing:
                    idx = existing[eid]
                    if len(text) > len(self.entity_texts[idx]):
                        self.entity_texts[idx] = text
                        updated_existing = True
                else:
                    to_embed_ids.append(eid)
                    to_embed_texts.append(text)

            if to_embed_ids:
                vecs = await self._embed_batched(to_embed_texts)
                self._ensure_index_dim(int(vecs.shape[1]))
                self.entity_index.add(vecs)
                self.entity_ids.extend(to_embed_ids)
                self.entity_texts.extend(to_embed_texts)
                self.save()
            elif updated_existing:
                self.save()

    async def rebuild_entities(self, entities: List[Dict[str, str]]) -> None:
        """Rebuild Entity FAISS index from remaining canonical graph entities."""
        new_ids: List[str] = []
        new_texts: List[str] = []
        for ent in entities:
            eid = ent["id"]
            if eid in new_ids:
                continue
            new_ids.append(eid)
            new_texts.append(f"{ent['name']} ({ent.get('type', 'Concept')}): {ent.get('description', '')}")

        vecs = await self._embed_batched(new_texts) if new_texts else None
        async with self._lock:
            self.entity_ids = new_ids
            self.entity_texts = new_texts
            self.entity_index = faiss.IndexFlatIP(self.dim)
            if vecs is not None and len(new_ids) > 0:
                self._ensure_index_dim(int(vecs.shape[1]))
                self.entity_index.add(vecs)
            self.save()

    async def search_chunks_dense(self, query_vec: np.ndarray, top_k: int = 8) -> List[Tuple[ChunkRecord, float]]:
        if self.chunk_index.ntotal == 0 or not self.chunks:
            return []
        k = min(top_k, self.chunk_index.ntotal)
        q = query_vec.reshape(1, -1).astype(np.float32)
        if q.shape[1] != self.chunk_index.d:
            return []
        scores, indices = self.chunk_index.search(q, k)
        results: List[Tuple[ChunkRecord, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[int(idx)], float(score)))
        return results

    def search_chunks_bm25(self, query: str, top_k: int = 8) -> List[Tuple[ChunkRecord, float]]:
        if not self.bm25 or not self.chunks:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results: List[Tuple[ChunkRecord, float]] = []
        for idx in ranked_indices:
            if scores[idx] > 0:
                results.append((self.chunks[int(idx)], float(scores[idx])))
        return results

    async def search_chunks_hybrid(
        self, query: str, query_vec: np.ndarray, top_k: int = 6, rrf_k: int = 60
    ) -> Dict[str, Any]:
        dense = await self.search_chunks_dense(query_vec, top_k=max(top_k * 2, 10))
        bm25 = self.search_chunks_bm25(query, top_k=max(top_k * 2, 10))

        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, ChunkRecord] = {}
        dense_map: Dict[str, float] = {}
        bm25_map: Dict[str, float] = {}

        chunk_idx_lookup = {c.chunk_id: idx for idx, c in enumerate(self.chunks)}
        q_flat = query_vec.reshape(-1).astype(np.float32)

        for rank, (chunk, score) in enumerate(dense, start=1):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            dense_map[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (chunk, score) in enumerate(bm25, start=1):
            cid = chunk.chunk_id
            chunk_map[cid] = chunk
            bm25_map[cid] = score
            if cid not in dense_map and self.chunk_index.ntotal == len(self.chunks):
                pos = chunk_idx_lookup.get(cid)
                if pos is not None and q_flat.shape[0] == self.chunk_index.d:
                    try:
                        vec = self.chunk_index.reconstruct(pos)
                        dense_map[cid] = float(np.dot(q_flat, vec))
                    except Exception:
                        pass
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        fused = [
            {
                "chunk": chunk_map[cid],
                "rrf_score": round(score, 5),
                "dense_score": round(dense_map.get(cid, 0.0), 4),
                "bm25_score": round(bm25_map.get(cid, 0.0), 4),
            }
            for cid, score in ordered
        ]

        return {
            "hybrid": fused,
            "dense": [{"chunk": c, "score": round(s, 4)} for c, s in dense[:top_k]],
            "bm25": [{"chunk": c, "score": round(s, 4)} for c, s in bm25[:top_k]],
        }

    async def search_entities(self, query_vec: np.ndarray, top_k: int = 6) -> List[Tuple[str, float]]:
        if self.entity_index.ntotal == 0 or not self.entity_ids:
            return []
        k = min(top_k, self.entity_index.ntotal)
        q = query_vec.reshape(1, -1).astype(np.float32)
        if q.shape[1] != self.entity_index.d:
            return []
        scores, indices = self.entity_index.search(q, k)
        out: List[Tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.entity_ids):
                out.append((self.entity_ids[int(idx)], float(score)))
        return out

    async def _rebuild_chunks_locked(self, remaining_chunks: List[ChunkRecord]) -> None:
        self.chunks = remaining_chunks
        self.chunk_index = faiss.IndexFlatIP(self.dim)
        if remaining_chunks:
            texts = [f"{c.doc_title}\n{c.text}" for c in remaining_chunks]
            vecs = await self._embed_batched(texts)
            self._ensure_index_dim(int(vecs.shape[1]))
            self.chunk_index.add(vecs)
        self._rebuild_bm25()

    async def rebuild_from_chunks(self, remaining_chunks: List[ChunkRecord]) -> None:
        async with self._lock:
            await self._rebuild_chunks_locked(remaining_chunks)
            self.save()

    async def delete_document(
        self, doc_id: str, remaining_entities: Optional[List[Dict[str, str]]] = None
    ) -> None:
        async with self._lock:
            self.documents.pop(doc_id, None)
            remaining = [c for c in self.chunks if c.doc_id != doc_id]
            self._vocab_cache = None
            self._vocab_cache_sig = None
            await self._rebuild_chunks_locked(remaining)
            self.save()
        if remaining_entities is not None:
            await self.rebuild_entities(remaining_entities)

    async def clear(self) -> None:
        async with self._lock:
            self.chunks = []
            self.entity_ids = []
            self.entity_texts = []
            self.documents = {}
            self.bm25 = None
            self._vocab_cache = None
            self._vocab_cache_sig = None
            self.chunk_index = faiss.IndexFlatIP(self.dim)
            self.entity_index = faiss.IndexFlatIP(self.dim)
            self.save()

    def get_documents(self) -> List[Dict[str, Any]]:
        chunk_counts: Dict[str, int] = {}
        for c in self.chunks:
            chunk_counts[c.doc_id] = chunk_counts.get(c.doc_id, 0) + 1

        docs: List[Dict[str, Any]] = []
        for did, meta in self.documents.items():
            actual_chunks = chunk_counts.get(did, 0)
            vector_indexed = actual_chunks > 0 and self.chunk_index.ntotal >= actual_chunks
            docs.append(
                {
                    **meta,
                    "actual_chunk_count": actual_chunks,
                    "vector_indexed": vector_indexed,
                }
            )
        docs.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return docs

    def stats(self) -> Dict[str, Any]:
        integrity_ok = (
            self.chunk_index.ntotal == len(self.chunks)
            and self.entity_index.ntotal == len(self.entity_ids)
        )
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "faiss_chunk_vectors": int(self.chunk_index.ntotal),
            "faiss_entity_vectors": int(self.entity_index.ntotal),
            "embedding_dimension": int(self.dim),
            "embedding_provider": settings.embedding_provider,
            "embedding_model": (
                settings.local_embedding_model
                if settings.embedding_provider == "local"
                else settings.openrouter_embedding_model
            ),
            "integrity_ok": integrity_ok,
        }


vector_store = HybridVectorStore()
