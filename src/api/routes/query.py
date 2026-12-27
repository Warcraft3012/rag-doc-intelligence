"""
src/api/routes/query.py
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.answering import NoDocuments, answer_events
from src.api.schemas import QueryRequest, QueryResponse

router = APIRouter()
logger = logging.getLogger(__name__)


def _events(request: Request, body: QueryRequest) -> Iterator[dict[str, Any]]:
    state = request.app.state
    return answer_events(
        body,
        state.hybrid_retriever,
        state.generator,
        state.checker,
        state.settings.min_rerank_score,
    )


@router.post("", response_model=QueryResponse)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    """
    Answer a question using hybrid retrieval + LLM generation.

    `status` is "answered", "no_evidence" (the documents don't cover it) or
    "llm_unavailable" (the passages were found, but no answer could be written).
    `checks` says for each sentence of the answer whether a source supports it.
    """
    try:
        *_, last = _events(request, body)
    except NoDocuments as exc:
        raise HTTPException(404, str(exc)) from exc
    return QueryResponse(**last["response"])


@router.post("/stream")
def query_stream(request: Request, body: QueryRequest) -> StreamingResponse:
    """The same, live: one JSON object per line. See src/answering.py for the events."""

    def lines() -> Iterator[str]:
        # The reply has already started, so a failure can only be reported inside it
        try:
            for event in _events(request, body):
                yield json.dumps(event) + "\n"
        except NoDocuments as exc:
            yield json.dumps({"event": "error", "detail": str(exc)}) + "\n"
        except Exception:
            logger.exception("Query failed")
            yield json.dumps({"event": "error", "detail": "Something went wrong."}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")
