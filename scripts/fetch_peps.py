#!/usr/bin/env python3
"""
scripts/fetch_peps.py

Fetches Python Enhancement Proposals (PEPs) from peps.python.org.
PEPs are ideal for a technical RAG demo:
  - Rich, structured technical content
  - Varied lengths and topics
  - Well-known enough that recruiters can verify Q&A accuracy
  - Many cross-references (tests inter-document retrieval)

Usage:
    python scripts/fetch_peps.py [--max 50] [--output data/raw]
"""

import argparse
import logging
import time
from pathlib import Path

import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# High-value PEPs covering core Python evolution
FEATURED_PEPS = [
    8,    # Style Guide for Python Code
    20,   # The Zen of Python
    257,  # Docstring Conventions
    289,  # Generator Expressions
    302,  # New Import Hooks
    328,  # Imports: Multi-Line and Absolute/Relative
    333,  # WSGI
    343,  # The "with" Statement
    380,  # Yield From
    405,  # Virtual Environments
    420,  # Implicit Namespace Packages
    428,  # pathlib
    443,  # Single-dispatch generic functions
    448,  # Additional Unpacking Generalizations
    465,  # Matrix Multiplication Operator
    484,  # Type Hints
    492,  # Coroutines with async and await
    498,  # Literal String Interpolation (f-strings)
    515,  # Underscores in Numeric Literals
    526,  # Variable Annotations
    544,  # Protocols
    557,  # Data Classes
    563,  # Postponed Evaluation of Annotations
    570,  # Positional-Only Parameters
    572,  # Assignment Expressions (walrus operator)
    585,  # Type Hinting Generics in Standard Collections
    589,  # TypedDict
    591,  # Adding a final qualifier
    593,  # Annotated Types
    604,  # Allow writing union types as X | Y
    612,  # Parameter Specification Variables
    616,  # String Methods to Remove Prefixes and Suffixes
    618,  # Star Unpacking
    634,  # Structural Pattern Matching (match statement)
    636,  # Structural Pattern Matching Tutorial
    647,  # User-Defined Type Guards
    649,  # Deferred Evaluation of Annotations
    654,  # Exception Groups
    655,  # Marking individual TypedDict items as required
    673,  # Self Type
    675,  # Arbitrary Literal String Type
    677,  # typing.Never
    678,  # With Statement
    681,  # Default Values for Dataclass Fields
    695,  # Type Parameter Syntax
    698,  # Override Decorator
    702,  # deprecation warnings
    709,  # Inlined comprehensions
    719,  # Remove the lock argument from multiprocessing
    724,  # Deprecate non-integer arguments to randrange
    729,  # Steering Council
]


def fetch_pep(pep_number: int, client: httpx.Client, output_dir: Path) -> bool:
    """Fetch a single PEP and save as .txt file."""
    output_path = output_dir / f"pep-{pep_number:04d}.txt"

    if output_path.exists():
        logger.debug("PEP %d already exists, skipping.", pep_number)
        return True

    url = f"https://peps.python.org/pep-{pep_number:04d}/"

    try:
        response = client.get(url, timeout=15.0)
        response.raise_for_status()

        # Strip HTML — extract just the PEP text content
        text = _extract_pep_text(response.text, pep_number)

        if len(text) < 200:
            logger.warning("PEP %d: content too short, skipping.", pep_number)
            return False

        output_path.write_text(text, encoding="utf-8")
        logger.info("✓ PEP %04d saved (%d chars)", pep_number, len(text))
        return True

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            logger.debug("PEP %d not found (404), skipping.", pep_number)
        else:
            logger.warning("PEP %d: HTTP %d", pep_number, e.response.status_code)
        return False
    except Exception as exc:
        logger.warning("PEP %d: %s", pep_number, exc)
        return False


def _extract_pep_text(html: str, pep_number: int) -> str:
    """Extract readable text from PEP HTML page."""
    import re

    # Remove script/style blocks
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Remove nav, header, footer elements
    html = re.sub(r"<(nav|header|footer)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", html)
    # Decode HTML entities
    for entity, char in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&nbsp;", " "), ("&#39;", "'"), ("&quot;", '"')]:
        text = text.replace(entity, char)
    # Collapse whitespace
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Add document header for metadata enrichment during chunking
    header = f"Python Enhancement Proposal: PEP {pep_number}\nSource: https://peps.python.org/pep-{pep_number:04d}/\n\n"
    return header + text.strip()


def main():
    parser = argparse.ArgumentParser(description="Fetch Python PEPs for RAG dataset")
    parser.add_argument("--max", type=int, default=len(FEATURED_PEPS), help="Maximum PEPs to fetch")
    parser.add_argument("--output", default="data/raw", help="Output directory")
    parser.add_argument("--delay", type=float, default=0.3, help="Delay between requests (seconds)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    peps_to_fetch = FEATURED_PEPS[:args.max]
    logger.info("Fetching %d PEPs → %s", len(peps_to_fetch), output_dir)

    success = 0
    with httpx.Client(headers={"User-Agent": "RAG-Research-Bot/1.0"}) as client:
        for i, pep_num in enumerate(peps_to_fetch):
            ok = fetch_pep(pep_num, client, output_dir)
            if ok:
                success += 1
            if i < len(peps_to_fetch) - 1:
                time.sleep(args.delay)

    logger.info("Done: %d/%d PEPs saved to %s", success, len(peps_to_fetch), output_dir)


if __name__ == "__main__":
    main()
