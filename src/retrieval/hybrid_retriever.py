"""
src/retrieval/hybrid_retriever.py

Hybrid retrieval via Reciprocal Rank Fusion (RRF) + optional cross-encoder re-ranking.

Architecture
------------
1. BM25 sparse search   → ranked list L₁  (lexical relevance)
2. Dense vector search  → ranked list L₂  (semantic relevance)
3. RRF fusion           → unified ranked list L₃
4. Cross-encoder        → re-ranked top-K from L₃  [optional, recommended]

Why RRF instead of weighted score averaging?
--------------------------------------------
Score distributions from BM25 and dense retrievers are on different scales and
vary per query. Normalising scores introduces bias. RRF operates only on *ranks*
(positions in each list), making it:
  - Scale-invariant: no normalisation needed
  - Robust: top results from either list get high fused scores
  - Empirically strong: consistently outperforms score-level fusion on BEIR

RRF formula:  score(d) = Σ 1 / (k + rank(d, Lᵢ))   where k=60 (standard)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker, RankedResult

logger = logging.getLogger(__name__)

# Standard RRF constant — lower k = more weight to top ranks
RRF_K = 60


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    score: float                        # final score (rerank or RRF)
    metadata: dict[str, Any]
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    def to_citation(self) -> dict[str, Any]:
        """Serialise to citation-friendly dict for API responses."""
        text = self.text.removeprefix(f"{self.metadata.get('title')}\n")
        return {
            "chunk_id": self.chunk_id,
            "excerpt": text,
            "score": round(self.score, 4),
            "document": self.metadata.get("title", self.metadata.get("doc_id", "Unknown")),
            "source": self.metadata.get("source", ""),
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
        }


@dataclass
class RetrievalDebugInfo:
    """Diagnostic info for evaluation and observability."""
    query: str
    bm25_candidates: int
    dense_candidates: int
    rrf_candidates: int
    final_results: int
    reranking_used: bool
    latency_ms: float
    component_latencies: dict[str, float] = field(default_factory=dict)


@dataclass
class SearchStep:
    """One finished step of a search, for showing it live."""
    name: str                           # keyword | meaning | merge | rerank
    ms: float
    results: list[Any]                  # best first; all have chunk_id, text and metadata


Steps = Generator[SearchStep, None, tuple[list[RetrievalResult], RetrievalDebugInfo]]


class HybridRetriever:
    """
    Production hybrid retriever combining BM25, dense search, and re-ranking.

    Parameters
    ----------
    bm25_index     : Built BM25 index (call build() before using retriever).
    dense_retriever: ChromaDB-backed dense retriever.
    reranker       : Cross-encoder reranker (optional but recommended).
    fetch_k        : Number of candidates to fetch from each retriever before fusion.
    rerank_k       : Number of fused candidates the reranker reads (the slowest step).
    """

    def __init__(
        self,
        bm25_index: BM25Index,
        dense_retriever: DenseRetriever,
        reranker: CrossEncoderReranker | None = None,
        fetch_k: int = 20,
        rerank_k: int = 10,
    ):
        self.bm25_index = bm25_index
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.fetch_k = fetch_k
        self.rerank_k = rerank_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True,
        doc_id: str | None = None,
    ) -> tuple[list[RetrievalResult], RetrievalDebugInfo]:
        """The whole search in one call. Same arguments and result as `retrieve_steps`."""
        steps = self.retrieve_steps(query, top_k, use_reranking, doc_id)
        while True:
            try:
                next(steps)
            except StopIteration as finished:
                results, debug = finished.value
                return results, debug

    def retrieve_steps(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True,
        doc_id: str | None = None,
    ) -> Steps:
        """
        Full hybrid retrieval pipeline, yielding each step as it finishes.

        Parameters
        ----------
        query         : User query.
        top_k         : Final number of results to return.
        use_reranking : Apply cross-encoder re-ranking on RRF candidates.
        doc_id        : Search inside this one document only.

        Returns
        -------
        (results, debug_info) — results sorted by final score descending.
        """
        t_start = time.perf_counter()
        component_latencies: dict[str, float] = {}

        # ── Stage 1: BM25 sparse search ───────────────────────────────────────
        t0 = time.perf_counter()
        bm25_results = (
            self.bm25_index.search(query, top_k=self.fetch_k, doc_id=doc_id)
            if self.bm25_index.is_built
            else []
        )
        component_latencies["bm25_ms"] = (time.perf_counter() - t0) * 1000
        yield SearchStep("keyword", component_latencies["bm25_ms"], bm25_results)

        # ── Stage 2: Dense vector search ─────────────────────────────────────
        t0 = time.perf_counter()
        dense_results = self.dense_retriever.search(
            query, top_k=self.fetch_k, filter_metadata={"doc_id": doc_id} if doc_id else None
        )
        component_latencies["dense_ms"] = (time.perf_counter() - t0) * 1000
        yield SearchStep("meaning", component_latencies["dense_ms"], dense_results)

        # ── Stage 3: RRF fusion ───────────────────────────────────────────────
        t0 = time.perf_counter()
        fused = self._reciprocal_rank_fusion(bm25_results, dense_results)
        component_latencies["fusion_ms"] = (time.perf_counter() - t0) * 1000

        # Build lookup maps for rank tracking
        bm25_rank_map = {r.chunk_id: i for i, r in enumerate(bm25_results)}
        dense_rank_map = {r.chunk_id: i for i, r in enumerate(dense_results)}
        merged = [
            RetrievalResult(
                chunk_id=cid,
                text=data["text"],
                score=data["rrf_score"],
                metadata=data["metadata"],
                bm25_rank=bm25_rank_map.get(cid),
                dense_rank=dense_rank_map.get(cid),
                rrf_score=data["rrf_score"],
            )
            for cid, data in fused.items()
        ]
        yield SearchStep("merge", component_latencies["fusion_ms"], merged)

        # ── Stage 4: Cross-encoder re-ranking (optional) ──────────────────────
        t0 = time.perf_counter()
        final_results: list[RetrievalResult] = []

        if use_reranking and self.reranker is not None and fused:
            # Feed the top fused candidates to cross-encoder
            candidates_for_rerank = [
                {
                    "chunk_id": cid,
                    "text": data["text"],
                    "score": data["rrf_score"],
                    "metadata": data["metadata"],
                }
                for cid, data in list(fused.items())[: max(self.rerank_k, top_k)]
            ]

            reranked: list[RankedResult] = self.reranker.rerank(
                query=query,
                candidates=candidates_for_rerank,
                top_k=top_k,
            )

            for r in reranked:
                final_results.append(
                    RetrievalResult(
                        chunk_id=r.chunk_id,
                        text=r.text,
                        score=r.rerank_score,
                        metadata=r.metadata,
                        bm25_rank=bm25_rank_map.get(r.chunk_id),
                        dense_rank=dense_rank_map.get(r.chunk_id),
                        rrf_score=fused.get(r.chunk_id, {}).get("rrf_score", 0.0),
                        rerank_score=r.rerank_score,
                    )
                )
        else:
            final_results = merged[:top_k]

        component_latencies["rerank_ms"] = (time.perf_counter() - t0) * 1000
        if use_reranking and self.reranker is not None:
            yield SearchStep("rerank", component_latencies["rerank_ms"], final_results)
        total_latency = (time.perf_counter() - t_start) * 1000

        debug = RetrievalDebugInfo(
            query=query,
            bm25_candidates=len(bm25_results),
            dense_candidates=len(dense_results),
            rrf_candidates=len(fused),
            final_results=len(final_results),
            reranking_used=use_reranking and self.reranker is not None,
            latency_ms=total_latency,
            component_latencies=component_latencies,
        )

        logger.info(
            "Hybrid retrieval: bm25=%d dense=%d rrf=%d final=%d | latency=%.0fms",
            len(bm25_results), len(dense_results), len(fused), len(final_results), total_latency,
        )
        return final_results, debug

    # ── RRF Implementation ────────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        bm25_results: list,
        dense_results: list,
    ) -> dict[str, dict[str, Any]]:
        """
        Merge BM25 and dense ranked lists using Reciprocal Rank Fusion.

        Returns a dict: chunk_id → {text, metadata, rrf_score}
        sorted by rrf_score descending.
        """
        scores: dict[str, float] = {}
        chunk_data: dict[str, dict[str, Any]] = {}

        # Score BM25 results
        for rank, result in enumerate(bm25_results):
            rrf = 1.0 / (RRF_K + rank + 1)
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + rrf
            chunk_data[result.chunk_id] = {
                "text": result.text,
                "metadata": result.metadata,
            }

        # Score dense results
        for rank, result in enumerate(dense_results):
            rrf = 1.0 / (RRF_K + rank + 1)
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + rrf
            if result.chunk_id not in chunk_data:
                chunk_data[result.chunk_id] = {
                    "text": result.text,
                    "metadata": result.metadata,
                }

        # Merge scores into data and sort
        fused = {
            cid: {**chunk_data[cid], "rrf_score": score}
            for cid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        }
        return fused
