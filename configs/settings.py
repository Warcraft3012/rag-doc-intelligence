"""
configs/settings.py
Centralised, env-driven configuration using Pydantic Settings v2.
All values are overridable via environment variables or a .env file.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    # Uses Groq when a key is set, else a local Ollama model when one is named,
    # else the app still runs and returns the matching passages without an answer.
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 2048
    ollama_model: str = ""
    ollama_base_url: str = "http://localhost:11434"
    checker_model: str = "cross-encoder/nli-deberta-v3-small"  # empty = don't check answers
    min_support: float = 0.5             # sentences below this are marked as not supported

    # ── Embeddings ───────────────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 64
    embedding_cache_dir: str = ".cache/embeddings"

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_persist_dir: str = ".chroma_db"
    chroma_collection_name: str = "rag_documents"

    # ── Retrieval ────────────────────────────────────────────────────────────
    retrieval_fetch_k: int = 20          # results taken from each search
    rerank_k: int = 10                   # fused candidates the reranker reads
    reranker_model: str = "Alibaba-NLP/gte-reranker-modernbert-base"
    # Compressed (int8) weights: about 2x faster on a CPU. Empty = full model.
    reranker_onnx_file: str = "onnx/model_int8.onnx"
    # Best passage below this = "not in the documents". Tuned for the reranker above and
    # set low on purpose: it stops unrelated questions, the LLM judges borderline ones.
    min_rerank_score: float = 0.84

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Evaluation ───────────────────────────────────────────────────────────
    eval_dataset_path: str = "data/eval_dataset.json"
    eval_report_path: str = "data/eval_report.json"

    # ── API ──────────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    max_upload_mb: int = 20

    @property
    def collection_name(self) -> str:
        """One collection per embedding model: vectors from two models must never mix."""
        return f"{self.chroma_collection_name}-{self.embedding_model.split('/')[-1]}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
