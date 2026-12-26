"""
src/retrieval/reranker.py

Cross-encoder re-ranking, with full or compressed (int8 ONNX) weights.

Why cross-encoders outperform bi-encoders for re-ranking
---------------------------------------------------------
Bi-encoders (used in dense retrieval) encode query and document independently,
then compare via dot product. This is fast but loses fine-grained interaction.

Cross-encoders process (query, document) pairs jointly through the full
transformer, enabling token-level attention across both. This captures
subtle relevance signals that bi-encoders miss — at the cost of O(N) inference
instead of a single dot product.

We apply cross-encoders only to the top-K candidates (typically 20) from
hybrid retrieval, because this is the slowest part of the search.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    chunk_id: str
    text: str
    rerank_score: float       # relevance from 0 to 1
    retrieval_score: float    # original hybrid score
    metadata: dict[str, Any]


class CrossEncoderReranker:
    """
    Re-ranks a list of candidate chunks using a cross-encoder model.

    Parameters
    ----------
    model_name : HuggingFace model id for the cross-encoder.
    onnx_file  : Compressed weights inside the model repository. Empty = full model.
    batch_size : Number of (query, doc) pairs to score per forward pass.
    """

    def __init__(
        self,
        model_name: str = "Alibaba-NLP/gte-reranker-modernbert-base",
        onnx_file: str = "",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        logger.info("Loading cross-encoder: %s %s", model_name, onnx_file)
        if onnx_file:
            import onnxruntime
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._session = onnxruntime.InferenceSession(
                hf_hub_download(model_name, onnx_file), providers=["CPUExecutionProvider"]
            )
            self._score = self._score_onnx
        else:
            from sentence_transformers import CrossEncoder
            from torch.nn import Sigmoid

            self._model = CrossEncoder(model_name, max_length=512, activation_fn=Sigmoid())
            self._score = self._score_full

    def _score_full(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.asarray(
            self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        )

    def _score_onnx(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        inputs = self._tokenizer(
            pairs, padding=True, truncation=True, max_length=512, return_tensors="np"
        )
        logits = self._session.run(None, {k: v.astype(np.int64) for k, v in inputs.items()})[0]
        return np.asarray(1 / (1 + np.exp(-logits.reshape(-1))))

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

        scores = self._score(pairs)

        # Attach scores back to candidates and sort
        scored: list[tuple[float, dict[str, Any]]] = sorted(
            zip(scores.tolist(), candidates, strict=True),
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
