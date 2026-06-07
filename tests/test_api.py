"""
tests/test_api.py

Integration tests for FastAPI routes using httpx TestClient.
Uses dependency overrides to mock heavy ML components.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


def make_mock_app():
    """Create FastAPI app with all ML dependencies mocked out."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def mock_lifespan(app):
        # Mock all heavy state
        settings = MagicMock()
        settings.embedding_model = "all-MiniLM-L6-v2"
        settings.groq_model = "llama-3.1-8b-instant"
        settings.retrieval_fetch_k = 20
        settings.eval_dataset_path = "data/eval_dataset.json"
        settings.eval_k_values = [1, 3, 5]

        mock_collection = MagicMock()
        mock_collection.count.return_value = 42

        mock_pipeline = MagicMock()
        mock_pipeline.collection = mock_collection
        mock_pipeline.get_all_chunks_for_bm25.return_value = ([], [], [])

        mock_bm25 = MagicMock()
        mock_bm25.corpus_size = 0
        mock_bm25.is_built = False

        mock_retriever = MagicMock()
        mock_generator = MagicMock()

        app.state.settings = settings
        app.state.ingestion_pipeline = mock_pipeline
        app.state.bm25_index = mock_bm25
        app.state.hybrid_retriever = mock_retriever
        app.state.generator = mock_generator
        yield

    app = FastAPI(lifespan=mock_lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    from src.api.routes.health import router as health_router
    app.include_router(health_router, tags=["health"])

    return app


@pytest.fixture
def client():
    app = make_mock_app()
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_schema(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "collection_size" in data
        assert "bm25_indexed" in data
        assert "embedding_model" in data
        assert "llm_model" in data

    def test_health_status_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"


class TestQuerySchema:
    """Test Pydantic schema validation without hitting the model."""

    def test_query_request_valid(self):
        from src.api.schemas import QueryRequest
        req = QueryRequest(question="What is PEP 572?", top_k=5, use_reranking=True)
        assert req.question == "What is PEP 572?"

    def test_query_request_strips_whitespace(self):
        from src.api.schemas import QueryRequest
        req = QueryRequest(question="  hello  ")
        assert req.question == "hello"

    def test_query_request_empty_raises(self):
        from src.api.schemas import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="   ")

    def test_query_request_top_k_bounds(self):
        from src.api.schemas import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="valid", top_k=0)
        with pytest.raises(ValidationError):
            QueryRequest(question="valid", top_k=21)

    def test_ingest_request_requires_urls(self):
        from src.api.schemas import IngestURLsRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            IngestURLsRequest(urls=[])

    def test_health_response_schema(self):
        from src.api.schemas import HealthResponse
        h = HealthResponse(
            status="ok",
            collection_size=100,
            bm25_indexed=95,
            embedding_model="all-MiniLM-L6-v2",
            llm_model="llama-3.1-8b-instant",
        )
        assert h.version == "1.0.0"


class TestLoaderUnit:

    def test_strip_html(self):
        from src.ingestion.loader import DocumentLoader
        loader = DocumentLoader()
        html = "<html><body><h1>Title</h1><p>Hello &amp; world</p></body></html>"
        text = loader._strip_html(html)
        assert "Title" in text
        assert "Hello & world" in text
        assert "<" not in text

    def test_load_text(self):
        from src.ingestion.loader import DocumentLoader
        loader = DocumentLoader()
        doc = loader.load_text("Some text content", doc_id="test_id")
        assert doc["text"] == "Some text content"
        assert doc["doc_id"] == "test_id"
        assert "source" in doc["metadata"]
