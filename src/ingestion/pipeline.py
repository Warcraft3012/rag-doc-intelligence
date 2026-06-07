"""
src/ingestion/pipeline.py

Orchestrates the full ingestion flow:
  load → chunk → embed → upsert into ChromaDB + build BM25 index

Designed to be idempotent: re-ingesting the same doc_id overwrites old chunks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.ingestion.chunker import DocumentChunker
from src.ingestion.embedder import Embedder
from src.ingestion.loader import DocumentLoader, RawDocument

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    doc_ids: list[str]
    total_chunks: int
    elapsed_seconds: float
    errors: list[str]


class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Responsibilities
    ----------------
    1. Load raw documents (files, URLs, inline text)
    2. Chunk with overlap-aware recursive splitting
    3. Embed with batched sentence-transformers
    4. Upsert into ChromaDB (idempotent by chunk_id)
    5. Register chunks into the shared BM25 index
    """

    def __init__(
        self,
        embedder: Embedder,
        chroma_client: chromadb.ClientAPI,
        collection_name: str,
        chunker: DocumentChunker | None = None,
        loader: DocumentLoader | None = None,
    ):
        self.embedder = embedder
        self.chunker = chunker or DocumentChunker()
        self.loader = loader or DocumentLoader()
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest_documents(self, raw_docs: list[RawDocument]) -> IngestionResult:
        """
        Ingest a list of pre-loaded RawDocuments.
        Use this when you already have text (e.g. from an API upload).
        """
        t0 = time.perf_counter()
        errors: list[str] = []
        all_doc_ids: list[str] = []
        total_chunks = 0

        for raw_doc in raw_docs:
            try:
                n = self._ingest_one(raw_doc)
                total_chunks += n
                all_doc_ids.append(raw_doc["doc_id"])
            except Exception as exc:
                msg = f"Failed to ingest doc_id={raw_doc.get('doc_id')}: {exc}"
                logger.error(msg)
                errors.append(msg)

        elapsed = time.perf_counter() - t0
        logger.info(
            "Ingestion complete: %d docs, %d chunks in %.2fs",
            len(all_doc_ids),
            total_chunks,
            elapsed,
        )
        return IngestionResult(
            doc_ids=all_doc_ids,
            total_chunks=total_chunks,
            elapsed_seconds=elapsed,
            errors=errors,
        )

    def ingest_files(self, paths: list[str]) -> IngestionResult:
        docs = [self.loader.load_file(p) for p in paths]
        return self.ingest_documents(docs)

    def ingest_directory(self, directory: str) -> IngestionResult:
        docs = self.loader.load_directory(directory)
        return self.ingest_documents(docs)

    def ingest_urls(self, urls: list[str]) -> IngestionResult:
        docs = self.loader.load_urls(urls)
        return self.ingest_documents(docs)

    def get_all_chunks_for_bm25(self) -> tuple[list[str], list[str], list[dict]]:
        """
        Fetch all stored chunks from ChromaDB for BM25 index construction.
        Returns (ids, documents, metadatas).
        """
        result = self.collection.get(include=["documents", "metadatas"])
        return result["ids"], result["documents"], result["metadatas"]

    # ── Private helpers ───────────────────────────────────────────────────────

    def _ingest_one(self, raw_doc: RawDocument) -> int:
        """Chunk, embed, and upsert one document. Returns chunk count."""
        # Delete existing chunks for this doc to ensure idempotency
        self._delete_doc_chunks(raw_doc["doc_id"])

        chunks = self.chunker.chunk_document(
            text=raw_doc["text"],
            doc_id=raw_doc["doc_id"],
            metadata=raw_doc.get("metadata", {}),
        )

        if not chunks:
            logger.warning("No chunks generated for doc_id=%s", raw_doc["doc_id"])
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[c.metadata for c in chunks],
        )

        logger.debug("Upserted %d chunks for doc_id=%s", len(chunks), raw_doc["doc_id"])
        return len(chunks)

    def _delete_doc_chunks(self, doc_id: str) -> None:
        """Remove all existing chunks belonging to doc_id."""
        try:
            existing = self.collection.get(
                where={"doc_id": {"$eq": doc_id}},
                include=[],
            )
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
                logger.debug("Deleted %d stale chunks for doc_id=%s", len(existing["ids"]), doc_id)
        except Exception as exc:
            logger.warning("Could not delete stale chunks for %s: %s", doc_id, exc)
