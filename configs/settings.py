"""
configs/settings.py
Centralised, env-driven configuration using Pydantic Settings v2.
All values are overridable via environment variables or a .env file.
"""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 1024

    # ── Embeddings ───────────────────────────────────────────────────────────
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64
    embedding_cache_dir: str = ".cache/embeddings"

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_persist_dir: str = ".chroma_db"
    chroma_collection_name: str = "rag_documents"

    # ── Retrieval ────────────────────────────────────────────────────────────
    retrieval_top_k: int = 5
    retrieval_fetch_k: int = 20          # candidates before reranking
    bm25_weight: float = 0.4
    dense_weight: float = 0.6
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranking: bool = True

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Evaluation ───────────────────────────────────────────────────────────
    eval_dataset_path: str = "data/eval_dataset.json"
    eval_k_values: list[int] = [1, 3, 5]

    # ── API ──────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # ── Data paths ───────────────────────────────────────────────────────────
    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"

    @property
    def chroma_persist_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    @property
    def raw_data_path(self) -> Path:
        return Path(self.data_raw_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
