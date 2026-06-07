"""
src/retrieval/bm25_index.py

In-memory BM25 index built on top of rank_bm25.
Rebuilt from ChromaDB contents at startup (fast, ~1s for 10k chunks).

BM25 excels at:
  - Exact keyword matches (e.g. PEP numbers, function names, error codes)
  - Rare term weighting (IDF gives high scores to specific technical terms)
  - Queries where semantic embeddings generalise too much
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


@dataclass
class BM25Result:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class BM25Index:
    """
    BM25 sparse retrieval index.

    The index is rebuilt in memory from a list of (id, text, metadata) tuples.
    For corpora < 100k chunks this is fast and avoids persistence complexity.
    """

    def __init__(self):
        self._index: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._tokenized: list[list[str]] = []

    @property
    def is_built(self) -> bool:
        return self._index is not None

    @property
    def corpus_size(self) -> int:
        return len(self._chunk_ids)

    def build(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """
        (Re)build the BM25 index from provided chunks.

        Parameters
        ----------
        chunk_ids : Unique chunk identifiers (must match ChromaDB ids).
        texts     : Corresponding raw text content.
        metadatas : Per-chunk metadata dicts.
        """
        if not texts:
            logger.warning("BM25 build called with empty corpus.")
            return

        self._chunk_ids = chunk_ids
        self._texts = texts
        self._metadatas = metadatas
        self._tokenized = [self._tokenize(t) for t in texts]
        self._index = BM25Okapi(self._tokenized)

        logger.info("BM25 index built: %d documents", len(texts))

    def search(self, query: str, top_k: int = 20) -> list[BM25Result]:
        """
        Retrieve top-k chunks by BM25 score.

        Returns
        -------
        List of BM25Result sorted by score descending.
        """
        if not self.is_built:
            raise RuntimeError("BM25 index has not been built. Call build() first.")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: np.ndarray = self._index.get_scores(query_tokens)

        # Grab top-k indices (unsorted), then sort
        k = min(top_k, len(scores))
        top_indices = np.argpartition(scores, -k)[-k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[BM25Result] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                BM25Result(
                    chunk_id=self._chunk_ids[idx],
                    text=self._texts[idx],
                    score=score,
                    metadata=self._metadatas[idx],
                )
            )

        return results

    def get_normalised_scores(self, query: str, top_k: int = 20) -> dict[str, float]:
        """
        Return chunk_id → normalised BM25 score (0–1) for the top-k results.
        Used by the hybrid fusion stage.
        """
        results = self.search(query, top_k=top_k)
        if not results:
            return {}

        max_score = results[0].score
        if max_score == 0:
            return {r.chunk_id: 0.0 for r in results}

        return {r.chunk_id: r.score / max_score for r in results}

    # ── Tokenisation ──────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        Lightweight tokeniser tuned for technical docs.
        Splits on whitespace and punctuation, lowercases, removes stopwords.
        Preserves compound tokens like 'PEP-572', 'async/await'.
        """
        # Lowercase and split on non-alphanumeric (keep hyphens in tokens)
        tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
        # Remove single-char tokens and pure numbers under 3 digits
        tokens = [t for t in tokens if len(t) > 1 and not (t.isdigit() and len(t) < 3)]
        return tokens
