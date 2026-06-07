"""
src/api/routes/query.py
"""

from __future__ import annotations

import time
import logging

from fastapi import APIRouter, Request, HTTPException

from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    CitationModel,
    RetrievalDebugModel,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """
    Answer a question using hybrid retrieval + LLM generation.

    Returns the answer with inline source citations and retrieval diagnostics.
    """
    t_start = time.perf_counter()

    hybrid_retriever = request.app.state.hybrid_retriever
    generator = request.app.state.generator

    try:
        # ── Retrieval ─────────────────────────────────────────────────────────
        filter_meta = (
            {"doc_id": {"$eq": body.filter_doc_id}} if body.filter_doc_id else None
        )
        results, debug = hybrid_retriever.retrieve(
            query=body.question,
            top_k=body.top_k,
            use_reranking=body.use_reranking,
        )

        if not results:
            raise HTTPException(
                status_code=404,
                detail="No relevant documents found. Try ingesting documents first.",
            )

        # ── Generation ────────────────────────────────────────────────────────
        gen_result = generator.generate(
            question=body.question,
            retrieved_chunks=results,
        )

        total_latency_ms = (time.perf_counter() - t_start) * 1000

        return QueryResponse(
            answer=gen_result.answer,
            sources=[
                CitationModel(
                    chunk_id=s["chunk_id"],
                    document=s["document"],
                    excerpt=s["excerpt"],
                    score=s["score"],
                    rerank_score=s.get("rerank_score"),
                    source=s.get("source", ""),
                )
                for s in gen_result.sources
            ],
            latency_ms=round(total_latency_ms, 1),
            model=gen_result.model,
            retrieval_debug=RetrievalDebugModel(
                bm25_candidates=debug.bm25_candidates,
                dense_candidates=debug.dense_candidates,
                rrf_candidates=debug.rrf_candidates,
                reranking_used=debug.reranking_used,
                retrieval_latency_ms=round(debug.latency_ms, 1),
                component_latencies={k: round(v, 1) for k, v in debug.component_latencies.items()},
            ),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
