"""
src/api/routes/health.py
"""
from fastapi import APIRouter, Request

from src.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    try:
        collection_size = state.ingestion_pipeline.collection.count()
    except Exception:
        collection_size = -1

    return HealthResponse(
        status="ok",
        collection_size=collection_size,
        bm25_indexed=state.bm25_index.corpus_size,
        embedding_model=state.settings.embedding_model,
        reranker_model=state.settings.reranker_model,
        llm_model=state.generator.model_name,
    )
