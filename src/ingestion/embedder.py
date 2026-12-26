"""
src/ingestion/embedder.py

Wraps sentence-transformers with:
  - Batched inference to avoid OOM on large corpora
  - Disk-based caching (sha256 keyed) so re-ingestion is instant
  - Normalised L2 embeddings for cosine similarity via dot product
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


def _batched(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class Embedder:
    """
    Embedding engine backed by a sentence-transformers model.

    Parameters
    ----------
    model_name   : HuggingFace model id or local path.
    batch_size   : Number of texts per inference call.
    cache_dir    : Directory for embedding cache. Set to None to disable.
    normalize    : L2-normalize embeddings (required for cosine via dot product).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 64,
        cache_dir: str | Path | None = ".cache/embeddings",
        normalize: bool = True,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._cache_dir = Path(cache_dir) if cache_dir else None

        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.embedding_dim: int = self._model.get_embedding_dimension() or 0
        logger.info("Embedding dim: %d", self.embedding_dim)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts, using cache where available.

        Returns
        -------
        np.ndarray of shape (N, embedding_dim), dtype float32.
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        result = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        # ── Cache lookup ──────────────────────────────────────────────────────
        for i, text in enumerate(texts):
            cached = self._load_from_cache(text) if self._cache_dir else None
            if cached is not None:
                result[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_indices:
            logger.debug(
                "Embedding %d/%d texts (cache hit: %d)",
                len(uncached_texts),
                len(texts),
                len(texts) - len(uncached_texts),
            )

        # ── Batched inference ─────────────────────────────────────────────────
        batch_embeddings: list[np.ndarray] = []
        for batch in _batched(uncached_texts, self.batch_size):
            emb = self._model.encode_document(
                batch,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            batch_embeddings.append(emb)

        if batch_embeddings:
            all_new = np.vstack(batch_embeddings).astype(np.float32)
            for local_idx, global_idx in enumerate(uncached_indices):
                result[global_idx] = all_new[local_idx]
                if self._cache_dir:
                    self._save_to_cache(texts[global_idx], all_new[local_idx])

        return result

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a question. Not cached: visitors' questions must not pile up on disk."""
        emb = self._model.encode_query(
            query, normalize_embeddings=self.normalize, show_progress_bar=False
        )
        return np.asarray(emb, dtype=np.float32)

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _cache_key(self, text: str) -> str:
        payload = f"{self.model_name}::{text}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_path(self, text: str) -> Path:
        key = self._cache_key(text)
        # Two-level directory sharding to avoid inode exhaustion
        return self._cache_dir / key[:2] / f"{key}.npy"  # type: ignore[operator]

    def _load_from_cache(self, text: str) -> np.ndarray | None:
        path = self._cache_path(text)
        if path.exists():
            try:
                return np.asarray(np.load(str(path)))
            except Exception:
                path.unlink(missing_ok=True)
        return None

    def _save_to_cache(self, text: str, embedding: np.ndarray) -> None:
        path = self._cache_path(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), embedding)
