#!/usr/bin/env python3
"""
scripts/load_samples.py

Downloads and indexes the sample documents, unless some documents are already there.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import chromadb

from configs.settings import get_settings


def main() -> None:
    settings = get_settings()
    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    for collection in client.list_collections():
        if collection.name == settings.collection_name and collection.count():
            return

    print("First start: loading 51 sample documents. This takes a few minutes.", flush=True)
    here = Path(__file__).parent
    for script in ("fetch_peps.py", "run_ingest.py"):
        subprocess.run([sys.executable, str(here / script)], check=True)


if __name__ == "__main__":
    main()
