"""
src/evaluation/metrics.py

Retrieval quality, judged by evidence instead of chunk ids. Each question comes
with the sentence that answers it, so the test stays valid when the chunking changes.

  - hit rate@K : share of questions whose evidence is inside the top K passages
  - MRR        : mean reciprocal rank, i.e. how high up the evidence appears
"""

from __future__ import annotations

import re

EVIDENCE_SHARE = 0.7  # part of the evidence that must be present to count as found


def _phrases(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 4]) for i in range(max(1, len(words) - 3))}


def evidence_rank(passages: list[str], evidence: str) -> int | None:
    """
    Position (from 1) at which the evidence has been found, or None.

    Passages add up, because a chunk boundary can cut the evidence in two.
    """
    wanted = _phrases(evidence)
    seen: set[tuple[str, ...]] = set()
    for rank, passage in enumerate(passages, start=1):
        seen |= _phrases(passage) & wanted
        if len(seen) >= EVIDENCE_SHARE * len(wanted):
            return rank
    return None


def hit_rate_at_k(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0
