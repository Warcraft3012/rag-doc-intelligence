"""
src/api/main.py

FastAPI application with:
  - Async lifespan: initialise all heavy singletons once at startup
  - Shared state for retriever, generator, pipeline
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request

from configs.settings import get_settings
from src.components import build_components

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=get_settings().log_level.upper(),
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
    logger.info("Starting RAG Document Intelligence Platform v%s", APP_VERSION)

    parts = build_components(settings)
    if parts.pipeline.bm25_index.corpus_size == 0:
        logger.warning("No documents yet. Run scripts/fetch_peps.py and scripts/run_ingest.py.")
    if parts.generator.model_name == "none":
        logger.warning("No GROQ_API_KEY or OLLAMA_MODEL set: search works, written answers do not.")

    # ── Attach to app state ───────────────────────────────────────────────────
    app.state.settings = settings
    app.state.ingestion_pipeline = parts.pipeline
    app.state.bm25_index = parts.pipeline.bm25_index
    app.state.hybrid_retriever = parts.retriever
    app.state.generator = parts.generator
    app.state.checker = parts.checker

    logger.info("All systems ready. API is live.")
    yield

    logger.info("Shutting down...")


def local_only(request: Request) -> None:
    """
    There is no login, so refuse other websites that reach this server through the
    visitor's browser: by a direct request (Origin) or by a renamed address (Host).
    """
    origin = request.headers.get("origin")
    # "api" is the name the Streamlit container uses, see docker-compose.yml
    if request.url.hostname not in ("localhost", "127.0.0.1", "api") or (
        origin is not None and origin != f"http://{request.headers['host']}"
    ):
        raise HTTPException(403, "Local use only.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Document Intelligence Platform",
        description="Hybrid search + cross-encoder re-ranking + LLM Q&A with source citations",
        version=APP_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        dependencies=[Depends(local_only)],
    )

    # ── Register routers ──────────────────────────────────────────────────────
    from src.api.routes.evaluate import router as evaluate_router
    from src.api.routes.health import router as health_router
    from src.api.routes.ingest import router as ingest_router
    from src.api.routes.query import router as query_router

    app.include_router(health_router, tags=["health"])
    app.include_router(ingest_router, prefix="/ingest", tags=["ingestion"])
    app.include_router(query_router, prefix="/query", tags=["query"])
    app.include_router(evaluate_router, prefix="/evaluate", tags=["evaluation"])

    return app


app = create_app()
