from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from app.config import settings

# Disable HuggingFace Xet CAS transfers before fastembed/huggingface_hub imports;
# standard HTTPS avoids CAS client reconstruction hangs on Windows/restricted networks.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Dual-mode embedding service:
    - Primary (default): Local ONNX fastembed (BAAI/bge-small-en-v1.5, 384d) — zero API quota burn.
    - Optional: OpenRouter Embeddings API (nvidia/nemotron-3.5-embed-8b:free).
    All output vectors are L2-normalized float32 arrays (384d for BGE) for cosine similarity in FAISS IndexFlatIP.
    """

    def __init__(self) -> None:
        self._local_model = None
        self._dim: int = 384
        self._init_lock = asyncio.Lock()
        self._ready: bool = False
        self._last_error: Optional[str] = None

    def _load_local_model_sync(self):
        if self._local_model is None:
            from fastembed import TextEmbedding

            cache_dir = str(settings.data_path / "model_cache")
            # Reuse existing temp fastembed cache if already populated, otherwise store persistently under data/model_cache
            temp_cache = os.path.join(os.environ.get("TEMP", ""), "fastembed_cache")
            selected_cache = temp_cache if temp_cache and os.path.isdir(temp_cache) else cache_dir
            os.makedirs(selected_cache, exist_ok=True)

            logger.info("Loading local fastembed model: %s (cache=%s)", settings.local_embedding_model, selected_cache)
            self._local_model = TextEmbedding(
                model_name=settings.local_embedding_model,
                cache_dir=selected_cache,
            )
            self._ready = True
            self._last_error = None
        return self._local_model

    async def _get_local_model(self):
        if self._local_model is not None:
            return self._local_model
        async with self._init_lock:
            if self._local_model is not None:
                return self._local_model
            try:
                return await asyncio.to_thread(self._load_local_model_sync)
            except Exception as exc:
                self._ready = False
                self._last_error = str(exc)
                logger.exception("FastEmbed model initialization failed: %s", exc)
                raise RuntimeError(
                    f"Failed to initialize embedding model '{settings.local_embedding_model}': {exc}"
                ) from exc

    async def warmup(self) -> bool:
        """Pre-load the local embedding model in a worker thread without blocking startup."""
        if settings.embedding_provider != "local":
            return True
        try:
            await self._get_local_model()
            return True
        except Exception as exc:
            logger.warning("Embedding warmup failed (will retry on demand): %s", exc)
            return False

    def status(self) -> Dict[str, Any]:
        return {
            "provider": settings.embedding_provider,
            "model": (
                settings.local_embedding_model
                if settings.embedding_provider == "local"
                else settings.openrouter_embedding_model
            ),
            "dimension": self._dim,
            "ready": self._ready if settings.embedding_provider == "local" else bool(settings.openrouter_api_key),
            "error": self._last_error,
        }

    @property
    def dimension(self) -> int:
        return self._dim

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (arr / norms).astype(np.float32)

    def _embed_local_sync(self, model, texts: List[str]) -> np.ndarray:
        raw = list(model.embed(texts))
        if not raw:
            return np.zeros((0, self._dim), dtype=np.float32)
        arr = np.vstack([np.asarray(v, dtype=np.float32) for v in raw])
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise RuntimeError(f"Unexpected embedding output shape {arr.shape} for {len(texts)} texts")
        if "bge-small" in settings.local_embedding_model.lower() and arr.shape[1] != 384:
            raise RuntimeError(f"Expected 384d embeddings for BGE-small, got {arr.shape[1]}d")
        self._dim = int(arr.shape[1])
        return self._normalize(arr)

    async def embed_texts(self, texts: List[str], provider_override: Optional[str] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        provider = provider_override or settings.embedding_provider
        if provider == "openrouter":
            if not settings.openrouter_api_key or settings.openrouter_api_key.startswith("your_"):
                raise RuntimeError("OpenRouter embedding provider selected, but OPENROUTER_API_KEY is not configured.")
            vecs = await self._embed_openrouter(texts)
            self._dim = int(vecs.shape[1])
            return self._normalize(vecs)

        model = await self._get_local_model()
        return await asyncio.to_thread(self._embed_local_sync, model, texts)

    async def embed_query(self, query: str) -> np.ndarray:
        prefixed = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge" in settings.local_embedding_model.lower() and settings.embedding_provider == "local"
            else query
        )
        vecs = await self.embed_texts([prefixed])
        return vecs[0]

    async def _embed_openrouter(self, texts: List[str]) -> np.ndarray:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.openrouter_base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.openrouter_embedding_model,
                    "input": texts,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            items = sorted(payload["data"], key=lambda x: x["index"])
            return np.asarray([item["embedding"] for item in items], dtype=np.float32)


embedding_service = EmbeddingService()
