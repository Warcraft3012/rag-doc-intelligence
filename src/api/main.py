"""
src/api/main.py

FastAPI application with:
  - Async lifespan: initialise all heavy singletons once at startup
  - Dependency injection for retriever, generator, pipeline
  - Structured JSON logging
  - CORS for Streamlit frontend
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import Any

import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from configs.settings import get_settings
from src.ingestion.chunker import DocumentChunker
from src.ingestion.embedder import Embedder
from src.ingestion.loader import DocumentLoader
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.generator import RAGGenerator

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── Shared application state ──────────────────────────────────────────────────
# Stored on app.state so routes can access via request.app.state.<attr>

APP_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Async lifespan context: runs setup before first request, teardown on shutdown.
    All ML models and DB connections are initialised here once.
    """
    settings = get_settings()
    logger.info("🚀 Starting RAG Document Intelligence Platform v%s", APP_VERSION)

    # ── Embedder ──────────────────────────────────────────────────────────────
    logger.info("Loading embedding model: %s", settings.embedding_model)
    embedder = Embedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        cache_dir=settings.embedding_cache_dir,
    )

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    logger.info("Connecting to ChromaDB at: %s", settings.chroma_persist_dir)
    chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

    # ── Ingestion pipeline ────────────────────────────────────────────────────
    ingestion_pipeline = IngestionPipeline(
        embedder=embedder,
        chroma_client=chroma_client,
        collection_name=settings.chroma_collection_name,
        chunker=DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        loader=DocumentLoader(),
    )

    # ── BM25 index (built from ChromaDB contents at startup) ──────────────────
    bm25_index = BM25Index()
    logger.info("Building BM25 index from stored chunks...")
    ids, documents, metadatas = ingestion_pipeline.get_all_chunks_for_bm25()
    if ids:
        bm25_index.build(ids, documents, metadatas)
        logger.info("BM25 index ready: %d chunks", len(ids))
    else:
        logger.warning(
            "ChromaDB collection is empty. Run scripts/fetch_peps.py and scripts/run_ingest.py first."
        )

    # ── Dense retriever ───────────────────────────────────────────────────────
    dense_retriever = DenseRetriever(
        embedder=embedder,
        chroma_client=chroma_client,
        collection_name=settings.chroma_collection_name,
    )

    # ── Cross-encoder reranker ────────────────────────────────────────────────
    logger.info("Loading cross-encoder reranker: %s", settings.reranker_model)
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)

    # ── Hybrid retriever ──────────────────────────────────────────────────────
    hybrid_retriever = HybridRetriever(
        bm25_index=bm25_index,
        dense_retriever=dense_retriever,
        reranker=reranker,
        fetch_k=settings.retrieval_fetch_k,
    )

    # ── LLM Generator ─────────────────────────────────────────────────────────
    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY not set — generation endpoints will fail.")

    generator = RAGGenerator(
        groq_api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=settings.groq_temperature,
        max_tokens=settings.groq_max_tokens,
    )

    # ── Attach to app state ───────────────────────────────────────────────────
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.chroma_client = chroma_client
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.bm25_index = bm25_index
    app.state.hybrid_retriever = hybrid_retriever
    app.state.generator = generator

    logger.info("✅ All systems ready. API is live.")
    yield

    logger.info("Shutting down...")


# ── FastAPI app ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Document Intelligence Platform",
        description="Hybrid search + cross-encoder re-ranking + LLM Q&A with source citations",
        version=APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Register routers ──────────────────────────────────────────────────────
    from src.api.routes.ingest import router as ingest_router
    from src.api.routes.query import router as query_router
    from src.api.routes.evaluate import router as evaluate_router
    from src.api.routes.health import router as health_router

    app.include_router(health_router, tags=["health"])
    app.include_router(ingest_router, prefix="/ingest", tags=["ingestion"])
    app.include_router(query_router, prefix="/query", tags=["query"])
    app.include_router(evaluate_router, prefix="/evaluate", tags=["evaluation"])

    return app


app = create_app()
