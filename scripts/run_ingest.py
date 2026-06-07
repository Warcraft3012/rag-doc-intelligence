#!/usr/bin/env python3
"""
scripts/run_ingest.py

CLI script to ingest the PEP dataset into ChromaDB.
Run this after fetch_peps.py.

Usage:
    python scripts/run_ingest.py [--data-dir data/raw]
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing .txt/.pdf files")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error("Data directory not found: %s. Run fetch_peps.py first.", data_dir)
        sys.exit(1)

    files = list(data_dir.glob("*.txt")) + list(data_dir.glob("*.pdf"))
    if not files:
        logger.error("No .txt or .pdf files found in %s", data_dir)
        sys.exit(1)

    logger.info("Found %d files to ingest.", len(files))

    # Import here to allow settings to load
    import chromadb
    from configs.settings import get_settings
    from src.ingestion.chunker import DocumentChunker
    from src.ingestion.embedder import Embedder
    from src.ingestion.loader import DocumentLoader
    from src.ingestion.pipeline import IngestionPipeline

    settings = get_settings()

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
        chunker=DocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        loader=DocumentLoader(),
    )

    result = pipeline.ingest_directory(str(data_dir))

    logger.info("=" * 60)
    logger.info("Ingestion complete!")
    logger.info("  Documents : %d", len(result.doc_ids))
    logger.info("  Chunks    : %d", result.total_chunks)
    logger.info("  Time      : %.2fs", result.elapsed_seconds)
    if result.errors:
        logger.warning("  Errors    : %d", len(result.errors))
        for err in result.errors:
            logger.warning("    %s", err)


if __name__ == "__main__":
    main()
