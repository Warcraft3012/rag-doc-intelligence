"""
src/ingestion/pipeline.py

Orchestrates the full ingestion flow:
  load → chunk → embed → upsert into ChromaDB + build BM25 index

Designed to be idempotent: re-ingesting the same doc_id overwrites old chunks.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import chromadb

from src.ingestion.chunker import DocumentChunker
from src.ingestion.embedder import Embedder
from src.ingestion.loader import DocumentLoader, RawDocument
from src.retrieval.bm25_index import BM25Index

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
        bm25_index: BM25Index | None = None,
    ):
        self.embedder = embedder
        self.chunker = chunker or DocumentChunker()
        self.loader = loader or DocumentLoader()
        self.bm25_index = bm25_index or BM25Index()
        self._lock = threading.Lock()  # one ingestion at a time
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

        with self._lock:
            for raw_doc in raw_docs:
                doc_id = raw_doc["doc_id"]
                try:
                    total_chunks += self._ingest_one(raw_doc)
                    all_doc_ids.append(doc_id)
                except ValueError as exc:
                    errors.append(f"{doc_id}: {exc}")
                except Exception:
                    logger.exception("Failed to ingest %s", doc_id)
                    errors.append(f"{doc_id}: could not be indexed (see the server log)")
            self.rebuild_bm25()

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
        docs, errors = self.loader.load_urls(urls)
        result = self.ingest_documents(docs)
        result.errors.extend(errors)
        return result

    def rebuild_bm25(self) -> None:
        """Rebuild the keyword index from everything stored in ChromaDB."""
        stored = self.collection.get(include=["documents", "metadatas"])
        self.bm25_index.build(
            stored["ids"], stored["documents"] or [], [dict(m) for m in stored["metadatas"] or []]
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _ingest_one(self, raw_doc: RawDocument) -> int:
        """Chunk, embed, and upsert one document. Returns chunk count."""
        chunks = self.chunker.chunk_document(
            text=raw_doc["text"],
            doc_id=raw_doc["doc_id"],
            metadata=raw_doc.get("metadata", {}),
        )

        if not chunks:
            raise ValueError("no readable text found")

        # Each chunk carries its document's title, so a passage that never names its
        # subject can still be found, and the reranker and LLM know where it is from.
        title = raw_doc.get("metadata", {}).get("title")
        texts = [f"{title}\n{c.text}" if title else c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        # Save first, then remove what a longer old version left over: a failure
        # in between can leave extra passages, but never lose the document.
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[c.metadata for c in chunks],
        )
        stored = self.collection.get(where={"doc_id": raw_doc["doc_id"]}, include=[])["ids"]
        if leftover := list(set(stored) - {c.chunk_id for c in chunks}):
            self.collection.delete(ids=leftover)

        logger.debug("Upserted %d chunks for doc_id=%s", len(chunks), raw_doc["doc_id"])
        return len(chunks)
