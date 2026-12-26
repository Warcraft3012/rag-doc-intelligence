"""
src/api/routes/query.py
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import CitationModel, QueryRequest, QueryResponse, RetrievalDebugModel, Status
from src.generation.generator import LLMUnavailable

router = APIRouter()
logger = logging.getLogger(__name__)

NOT_FOUND = "The documents don't seem to cover this question, so I haven't guessed an answer."


@router.post("", response_model=QueryResponse)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    """
    Answer a question using hybrid retrieval + LLM generation.

    `status` is "answered", "no_evidence" (nothing relevant enough was found) or
    "llm_unavailable" (the passages were found, but no answer could be written).
    """
    t_start = time.perf_counter()
    state = request.app.state

    results, debug = state.hybrid_retriever.retrieve(
        query=body.question,
        top_k=body.top_k,
        use_reranking=body.use_reranking,
        doc_id=body.filter_doc_id,
    )
    if not results:
        raise HTTPException(404, "No documents to search. Add some first.")

    # Only the reranker's scores mean the same thing from one question to the next.
    best = results[0].rerank_score
    status: Status
    if best is not None and best < state.settings.min_rerank_score:
        status, answer, results = "no_evidence", NOT_FOUND, []
    else:
        try:
            answer = state.generator.generate(body.question, results).answer
            status = "answered"
        except LLMUnavailable as exc:
            status = "llm_unavailable"
            answer = f"No written answer, because {exc}. These are the most relevant passages."

    return QueryResponse(
        status=status,
        answer=answer,
        sources=[CitationModel(**r.to_citation()) for r in results],
        latency_ms=round((time.perf_counter() - t_start) * 1000, 1),
        model=state.generator.model_name,
        retrieval_debug=RetrievalDebugModel(
            bm25_candidates=debug.bm25_candidates,
            dense_candidates=debug.dense_candidates,
            rrf_candidates=debug.rrf_candidates,
            reranking_used=debug.reranking_used,
            best_rerank_score=best,
            retrieval_latency_ms=round(debug.latency_ms, 1),
            component_latencies={k: round(v, 1) for k, v in debug.component_latencies.items()},
        ),
    )
