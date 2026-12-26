#!/usr/bin/env python3
"""
scripts/run_ingest.py

Adds every document in a folder to the index. Run this after fetch_peps.py.

Usage:
    python scripts/run_ingest.py [--data-dir data/raw]
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.settings import get_settings
from src.components import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument("--data-dir", default="data/raw", help="Folder with .txt/.md/.pdf files")
    args = parser.parse_args()

    if not Path(args.data_dir).is_dir():
        sys.exit(f"Folder not found: {args.data_dir}. Run scripts/fetch_peps.py first.")

    result = build_pipeline(get_settings()).ingest_directory(args.data_dir)
    for error in result.errors:
        logger.warning(error)
    if not result.doc_ids:
        sys.exit(f"No documents could be added from {args.data_dir}")
    logger.info(
        "Added %d documents, %d chunks in %.1fs",
        len(result.doc_ids), result.total_chunks, result.elapsed_seconds,
    )


if __name__ == "__main__":
    main()
