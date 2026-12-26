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
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.loader import html_title, html_to_text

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
    333,  # Python Web Server Gateway Interface v1.0
    343,  # The “with” Statement
    380,  # Syntax for Delegating to a Subgenerator
    405,  # Python Virtual Environments
    420,  # Implicit Namespace Packages
    428,  # The pathlib module – object-oriented filesystem paths
    443,  # Single-dispatch generic functions
    448,  # Additional Unpacking Generalizations
    465,  # A dedicated infix operator for matrix multiplication
    484,  # Type Hints
    492,  # Coroutines with async and await syntax
    498,  # Literal String Interpolation
    515,  # Underscores in Numeric Literals
    526,  # Syntax for Variable Annotations
    544,  # Protocols: Structural subtyping (static duck typing)
    557,  # Data Classes
    563,  # Postponed Evaluation of Annotations
    570,  # Python Positional-Only Parameters
    572,  # Assignment Expressions
    585,  # Type Hinting Generics In Standard Collections
    589,  # TypedDict: Type Hints for Dictionaries with a Fixed Set of Keys
    591,  # Adding a final qualifier to typing
    593,  # Flexible function and variable annotations
    604,  # Allow writing union types as X | Y
    612,  # Parameter Specification Variables
    616,  # String methods to remove prefixes and suffixes
    618,  # Add Optional Length-Checking To zip
    634,  # Structural Pattern Matching: Specification
    636,  # Structural Pattern Matching: Tutorial
    647,  # User-Defined Type Guards
    649,  # Deferred Evaluation Of Annotations Using Descriptors
    654,  # Exception Groups and except*
    655,  # Marking individual TypedDict items as required or potentially-missing
    673,  # Self Type
    675,  # Arbitrary Literal String Type
    677,  # Callable Type Syntax
    678,  # Enriching Exceptions with Notes
    681,  # Data Class Transforms
    695,  # Type Parameter Syntax
    698,  # Override Decorator for Static Typing
    702,  # Marking deprecations using the type system
    709,  # Inlined comprehensions
    719,  # Python 3.13 Release Schedule
    724,  # Stricter Type Guards
    729,  # Typing governance process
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
        # A table of contents names every topic but explains none, so it only misleads search
        page = re.sub(r'<section id="contents">.*?</section>', "", response.text, flags=re.S)
        body = html_to_text(page)
        text = f"# {html_title(response.text) or f'PEP {pep_number}'}\nSource: {url}\n\n{body}"

        if len(body) < 200:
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
