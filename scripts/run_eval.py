#!/usr/bin/env python3
"""
scripts/run_eval.py

CLI evaluation runner. Compares baseline vs hybrid retrieval
and outputs a full metrics report.

Usage:
    python scripts/run_eval.py --k 1 3 5 --output results/eval_report.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation pipeline")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5], help="K values for P@K and NDCG@K")
    parser.add_argument("--output", default="results/eval_report.json", help="Output path for report")
    parser.add_argument("--eval-dataset", default="data/eval_dataset.json")
    args = parser.parse_args()

    import chromadb
    from configs.settings import get_settings
    from src.ingestion.embedder import Embedder
    from src.ingestion.pipeline import IngestionPipeline
    from src.ingestion.chunker import DocumentChunker
    from src.ingestion.loader import DocumentLoader
    from src.retrieval.bm25_index import BM25Index
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import CrossEncoderReranker
    from src.generation.generator import RAGGenerator
    from src.evaluation.runner import EvaluationRunner

    settings = get_settings()

    logger.info("Initialising components...")

    embedder = Embedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        cache_dir=settings.embedding_cache_dir,
    )

    chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

    pipeline = IngestionPipeline(
        embedder=embedder,
        chroma_client=chroma_client,
        collection_name=settings.chroma_collection_name,
        chunker=DocumentChunker(),
        loader=DocumentLoader(),
    )

    bm25_index = BM25Index()
    ids, documents, metadatas = pipeline.get_all_chunks_for_bm25()
    if not ids:
        logger.error("ChromaDB is empty. Run run_ingest.py first.")
        sys.exit(1)

    bm25_index.build(ids, documents, metadatas)
    logger.info("BM25 index built: %d chunks", len(ids))

    dense_retriever = DenseRetriever(embedder, chroma_client, settings.chroma_collection_name)
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)

    hybrid_retriever = HybridRetriever(
        bm25_index=bm25_index,
        dense_retriever=dense_retriever,
        reranker=reranker,
        fetch_k=settings.retrieval_fetch_k,
    )

    generator = RAGGenerator(
        groq_api_key=settings.groq_api_key,
        model=settings.groq_model,
    )

    runner = EvaluationRunner(
        hybrid_retriever=hybrid_retriever,
        generator=generator,
        eval_dataset_path=args.eval_dataset,
        k_values=args.k,
    )

    logger.info("Running evaluation...")
    report = runner.run(output_path=args.output)

    # ── Pretty print results ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    delta = report.delta_summary()
    for metric, values in delta.items():
        print(f"\n  {metric.upper()}")
        print(f"    Baseline : {values['baseline']:.4f}")
        print(f"    Hybrid   : {values['hybrid']:.4f}")
        sign = "+" if values['delta'] >= 0 else ""
        print(f"    Δ        : {sign}{values['delta']:.4f} ({sign}{values['pct_gain']:.1f}%)")

    print(f"\n  BERTScore F1 : {report.generation.bert_score_f1:.4f}")
    print(f"  Avg Latency  : {report.avg_latency_ms:.0f}ms")
    print(f"  P95 Latency  : {report.p95_latency_ms:.0f}ms")
    print(f"  SLA (<2000ms): {'✅ PASS' if report.avg_latency_ms < 2000 else '❌ FAIL'}")
    print(f"\n  Full report  : {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
