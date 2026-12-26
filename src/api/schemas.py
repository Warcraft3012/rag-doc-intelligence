"""
src/api/schemas.py
Pydantic v2 request and response models for the FastAPI layer.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# ── Ingest ────────────────────────────────────────────────────────────────────

class IngestURLsRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=20, description="Web pages to add")


class IngestResponse(BaseModel):
    doc_ids: list[str]
    total_chunks: int
    elapsed_seconds: float
    errors: list[str] = Field(default_factory=list)
    message: str


# ── Query ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = Field(default=True)
    filter_doc_id: str | None = Field(None, description="Restrict search to a single document")

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class CitationModel(BaseModel):
    chunk_id: str
    document: str
    excerpt: str
    score: float
    bm25_rank: int | None = Field(None, description="Position in the keyword search, from 0")
    dense_rank: int | None = Field(None, description="Position in the meaning search, from 0")
    rerank_score: float | None = None
    source: str = ""


class SentenceCheckModel(BaseModel):
    text: str
    supported: bool
    score: float
    source: int = Field(description="Number of the best matching source, from 1")


class RetrievalDebugModel(BaseModel):
    bm25_candidates: int
    dense_candidates: int
    rrf_candidates: int
    reranking_used: bool
    best_rerank_score: float | None = None
    retrieval_latency_ms: float
    component_latencies: dict[str, float]


Status = Literal["answered", "no_evidence", "llm_unavailable"]


class QueryResponse(BaseModel):
    status: Status
    answer: str
    checks: list[SentenceCheckModel] = Field(default_factory=list)
    sources: list[CitationModel]
    latency_ms: float
    model: str
    retrieval_debug: RetrievalDebugModel | None = None


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    collection_size: int
    bm25_indexed: int
    embedding_model: str
    reranker_model: str
    llm_model: str
    version: str = "1.0.0"
