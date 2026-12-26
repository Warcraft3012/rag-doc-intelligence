"""
src/answering.py

One question from start to finish, as a stream of events:

  step   : a search step finished, with its time and best results
  token  : the next piece of the written answer
  answer : the complete response, after its sentences were checked

`POST /query` returns only the last event; `POST /query/stream` sends them all.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from typing import Any

from src.api.schemas import (
    CitationModel,
    QueryRequest,
    QueryResponse,
    RetrievalDebugModel,
    SentenceCheckModel,
    Status,
)
from src.generation.checker import AnswerChecker
from src.generation.generator import LLMUnavailable, RAGGenerator
from src.generation.prompt_templates import REFUSAL
from src.retrieval.hybrid_retriever import HybridRetriever, SearchStep

logger = logging.getLogger(__name__)

NOT_FOUND = "The documents don't seem to cover this question, so I haven't guessed an answer."
SHOWN_PER_STEP = 5


class NoDocuments(LookupError):
    """There is nothing to search."""


def _step_event(step: SearchStep) -> dict[str, Any]:
    return {
        "event": "step",
        "name": step.name,
        "ms": round(step.ms, 1),
        "found": len(step.results),
        "top": [
            {
                "chunk_id": r.chunk_id,
                "document": r.metadata.get("title", r.metadata.get("doc_id", "")),
                "score": round(float(r.score), 4),
            }
            for r in step.results[:SHOWN_PER_STEP]
        ],
    }


def answer_events(
    body: QueryRequest,
    retriever: HybridRetriever,
    generator: RAGGenerator,
    checker: AnswerChecker | None,
    min_rerank_score: float,
) -> Iterator[dict[str, Any]]:
    t_start = time.perf_counter()

    search = retriever.retrieve_steps(
        body.question, body.top_k, body.use_reranking, body.filter_doc_id
    )
    while True:
        try:
            yield _step_event(next(search))
        except StopIteration as finished:
            results, debug = finished.value
            break
    if not results:
        raise NoDocuments("No documents to search. Add some first.")

    timings = dict(debug.component_latencies)
    checks: list[SentenceCheckModel] = []
    status: Status
    # Only the reranker's scores mean the same thing from one question to the next.
    best = results[0].rerank_score
    if best is not None and best < min_rerank_score:
        status, answer, results = "no_evidence", NOT_FOUND, []
    else:
        t0 = time.perf_counter()
        answer = ""
        try:
            for piece in generator.stream(body.question, results):
                answer += piece
                yield {"event": "token", "text": piece}
            status = "no_evidence" if REFUSAL.rstrip(".") in answer else "answered"
        except LLMUnavailable as exc:
            status = "llm_unavailable"
            answer = f"No written answer, because {exc}. These are the most relevant passages."
        timings["answer_ms"] = (time.perf_counter() - t0) * 1000

        if status == "answered" and checker is not None:
            t0 = time.perf_counter()
            checks = [
                SentenceCheckModel(text=c.text, supported=c.supported, score=c.score, source=c.source)
                for c in checker.check(answer, [r.to_citation()["excerpt"] for r in results])
            ]
            if checks:
                timings["check_ms"] = (time.perf_counter() - t0) * 1000

    response = QueryResponse(
        status=status,
        answer=answer,
        checks=checks,
        sources=[CitationModel(**r.to_citation()) for r in results],
        latency_ms=round((time.perf_counter() - t_start) * 1000, 1),
        model=generator.model_name,
        retrieval_debug=RetrievalDebugModel(
            bm25_candidates=debug.bm25_candidates,
            dense_candidates=debug.dense_candidates,
            rrf_candidates=debug.rrf_candidates,
            reranking_used=debug.reranking_used,
            best_rerank_score=best,
            retrieval_latency_ms=round(debug.latency_ms, 1),
            component_latencies={k: round(v, 1) for k, v in timings.items()},
        ),
    )
    yield {"event": "answer", "response": response.model_dump()}
