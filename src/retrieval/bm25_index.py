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
        self._data: tuple[BM25Okapi | None, list[str], list[str], list[dict[str, Any]]] = (
            None, [], [], [],
        )

    @property
    def is_built(self) -> bool:
        return self._data[0] is not None

    @property
    def corpus_size(self) -> int:
        return len(self._data[1])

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
        # Swapped in one step, so a search running during a rebuild never sees half of each.
        index = BM25Okapi([self._tokenize(t) for t in texts]) if texts else None
        self._data = (index, chunk_ids, texts, metadatas)

        logger.info("BM25 index built: %d documents", len(texts))

    def search(self, query: str, top_k: int = 20, doc_id: str | None = None) -> list[BM25Result]:
        """
        Retrieve top-k chunks by BM25 score, optionally from one document only.

        Returns
        -------
        List of BM25Result sorted by score descending.
        """
        index, chunk_ids, texts, metadatas = self._data
        if index is None:
            raise RuntimeError("BM25 index has not been built. Call build() first.")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores: np.ndarray = index.get_scores(query_tokens)
        if doc_id is not None:
            scores = np.where([m.get("doc_id") == doc_id for m in metadatas], scores, 0.0)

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
                    chunk_id=chunk_ids[idx],
                    text=texts[idx],
                    score=score,
                    metadata=metadatas[idx],
                )
            )

        return results

    # ── Tokenisation ──────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        Lowercase words and numbers. Single characters stay: without them
        "PEP 8" would become just "pep". "PEP-572" gives the same tokens as "PEP 572".
        """
        return re.findall(r"[a-z0-9_]+", text.lower())
