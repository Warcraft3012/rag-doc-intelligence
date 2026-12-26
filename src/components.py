"""
src/components.py

Builds the whole system from the settings. The API and the scripts share this,
so what gets evaluated is exactly what gets served.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from configs.settings import Settings
from src.generation.checker import AnswerChecker
from src.generation.generator import RAGGenerator, create_llm
from src.ingestion.chunker import DocumentChunker
from src.ingestion.embedder import Embedder
from src.ingestion.loader import DocumentLoader
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


@dataclass
class Components:
    pipeline: IngestionPipeline
    retriever: HybridRetriever
    generator: RAGGenerator
    checker: AnswerChecker | None


def build_pipeline(settings: Settings) -> IngestionPipeline:
    """Everything needed to add documents, with the keyword index loaded."""
    pipeline = IngestionPipeline(
        embedder=Embedder(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            cache_dir=settings.embedding_cache_dir,
        ),
        chroma_client=chromadb.PersistentClient(path=settings.chroma_persist_dir),
        collection_name=settings.collection_name,
        chunker=DocumentChunker(settings.chunk_size, settings.chunk_overlap),
        loader=DocumentLoader(max_bytes=settings.max_upload_mb * 1024 * 1024),
    )
    pipeline.rebuild_bm25()
    return pipeline


def build_components(settings: Settings) -> Components:
    pipeline = build_pipeline(settings)
    retriever = HybridRetriever(
        bm25_index=pipeline.bm25_index,
        dense_retriever=DenseRetriever(pipeline.embedder, pipeline.collection),
        reranker=CrossEncoderReranker(settings.reranker_model, settings.reranker_onnx_file),
        fetch_k=settings.retrieval_fetch_k,
        rerank_k=settings.rerank_k,
    )
    llm, model_name = create_llm(settings)
    checker = (
        AnswerChecker(pipeline.embedder, settings.checker_model, settings.min_support)
        if llm and settings.checker_model
        else None
    )
    return Components(pipeline, retriever, RAGGenerator(llm, model_name), checker)
