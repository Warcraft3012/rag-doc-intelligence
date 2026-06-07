"""
src/retrieval/reranker.py

Cross-encoder re-ranking with ms-marco-MiniLM-L-6-v2.

Why cross-encoders outperform bi-encoders for re-ranking
---------------------------------------------------------
Bi-encoders (used in dense retrieval) encode query and document independently,
then compare via dot product. This is fast but loses fine-grained interaction.

Cross-encoders process (query, document) pairs jointly through the full
transformer, enabling token-level attention across both. This captures
subtle relevance signals that bi-encoders miss — at the cost of O(N) inference
instead of a single dot product.

We apply cross-encoders only to the top-K candidates (typically 20) from
hybrid retrieval, keeping latency acceptable (~300ms for 20 pairs).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    chunk_id: str
    text: str
    rerank_score: float       # cross-encoder logit score (unbounded, higher = better)
    retrieval_score: float    # original hybrid score
    metadata: dict[str, Any]


class CrossEncoderReranker:
    """
    Re-ranks a list of candidate chunks using a cross-encoder model.

    Parameters
    ----------
    model_name : HuggingFace model id for the cross-encoder.
    batch_size : Number of (query, doc) pairs to score per forward pass.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        logger.info("Loading cross-encoder: %s", model_name)
        self._model = CrossEncoder(model_name, max_length=512)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[RankedResult]:
        """
        Re-rank candidate chunks and return the top-k.

        Parameters
        ----------
        query      : Original user query.
        candidates : List of dicts with keys: chunk_id, text, score, metadata.
        top_k      : Number of results to return after re-ranking.

        Returns
        -------
        List of RankedResult sorted by rerank_score descending.
        """
        if not candidates:
            return []

        # Build (query, passage) pairs for cross-encoder input
        pairs = [(query, c["text"]) for c in candidates]

        # Score all pairs — cross-encoder returns raw logits
        scores: np.ndarray = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Attach scores back to candidates and sort
        scored: list[tuple[float, dict[str, Any]]] = sorted(
            zip(scores.tolist(), candidates),
            key=lambda x: x[0],
            reverse=True,
        )

        results = [
            RankedResult(
                chunk_id=cand["chunk_id"],
                text=cand["text"],
                rerank_score=float(score),
                retrieval_score=float(cand.get("score", 0.0)),
                metadata=cand.get("metadata", {}),
            )
            for score, cand in scored[:top_k]
        ]

        logger.debug(
            "Re-ranked %d candidates → top-%d (best score: %.4f)",
            len(candidates),
            top_k,
            results[0].rerank_score if results else 0.0,
        )
        return results
