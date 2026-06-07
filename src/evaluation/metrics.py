"""
src/evaluation/metrics.py

Retrieval and generation quality metrics:
  - Precision@K         : fraction of top-K results that are relevant
  - NDCG@K              : Normalised Discounted Cumulative Gain (rank-sensitive)
  - BERTScore F1        : semantic similarity between generated and reference answers
  - Mean Reciprocal Rank: position of first relevant result
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    precision_at_k: dict[int, float] = field(default_factory=dict)
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    num_queries: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "precision": {f"@{k}": round(v, 4) for k, v in self.precision_at_k.items()},
            "ndcg": {f"@{k}": round(v, 4) for k, v in self.ndcg_at_k.items()},
            "mrr": round(self.mrr, 4),
            "num_queries": self.num_queries,
        }


@dataclass
class GenerationMetrics:
    bert_score_precision: float = 0.0
    bert_score_recall: float = 0.0
    bert_score_f1: float = 0.0
    num_evaluated: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "bert_score": {
                "precision": round(self.bert_score_precision, 4),
                "recall": round(self.bert_score_recall, 4),
                "f1": round(self.bert_score_f1, 4),
            },
            "num_evaluated": self.num_evaluated,
        }


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Fraction of top-K retrieved chunks that are relevant.

    P@K = |{retrieved_top_k} ∩ {relevant}| / K
    """
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / k if k > 0 else 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Normalised Discounted Cumulative Gain at K.

    Rewards systems that place relevant results at higher ranks.
    DCG = Σ rel_i / log2(i + 2)   (i is 0-indexed rank)
    NDCG = DCG / IDCG              (IDCG = ideal DCG with all relevant at top)
    """
    top_k = retrieved_ids[:k]

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, cid in enumerate(top_k)
        if cid in relevant_ids
    )

    # Ideal DCG: all relevant docs at the top
    ideal_len = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_len))

    return dcg / idcg if idcg > 0 else 0.0


def mean_reciprocal_rank(
    retrieved_ids_list: list[list[str]],
    relevant_ids_list: list[set[str]],
) -> float:
    """
    MRR = mean of 1/rank_first_relevant across all queries.
    Returns 0 if no relevant result is found for a query.
    """
    reciprocal_ranks: list[float] = []
    for retrieved, relevant in zip(retrieved_ids_list, relevant_ids_list):
        rr = 0.0
        for rank, cid in enumerate(retrieved, start=1):
            if cid in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def aggregate_retrieval_metrics(
    queries_retrieved: list[list[str]],
    queries_relevant: list[set[str]],
    k_values: list[int] = None,
) -> RetrievalMetrics:
    """
    Compute aggregated retrieval metrics across multiple queries.

    Parameters
    ----------
    queries_retrieved : Per-query list of retrieved chunk IDs (in rank order).
    queries_relevant  : Per-query set of ground-truth relevant chunk IDs.
    k_values          : List of K values to evaluate at.
    """
    k_values = k_values or [1, 3, 5]

    precision_sums: dict[int, float] = {k: 0.0 for k in k_values}
    ndcg_sums: dict[int, float] = {k: 0.0 for k in k_values}
    n = len(queries_retrieved)

    for retrieved, relevant in zip(queries_retrieved, queries_relevant):
        for k in k_values:
            precision_sums[k] += precision_at_k(retrieved, relevant, k)
            ndcg_sums[k] += ndcg_at_k(retrieved, relevant, k)

    mrr = mean_reciprocal_rank(queries_retrieved, queries_relevant)

    return RetrievalMetrics(
        precision_at_k={k: precision_sums[k] / n for k in k_values} if n > 0 else {},
        ndcg_at_k={k: ndcg_sums[k] / n for k in k_values} if n > 0 else {},
        mrr=mrr,
        num_queries=n,
    )


# ── Generation metrics ────────────────────────────────────────────────────────

def compute_bert_score(
    predictions: list[str],
    references: list[str],
    lang: str = "en",
) -> GenerationMetrics:
    """
    Compute BERTScore between generated answers and reference answers.

    BERTScore uses contextual embeddings from a pre-trained BERT model to
    compare token-level semantic similarity — far more meaningful than BLEU
    for open-ended generation.

    Requires: pip install bert-score
    """
    try:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            predictions,
            references,
            lang=lang,
            rescale_with_baseline=True,
            verbose=False,
        )

        return GenerationMetrics(
            bert_score_precision=float(P.mean()),
            bert_score_recall=float(R.mean()),
            bert_score_f1=float(F1.mean()),
            num_evaluated=len(predictions),
        )

    except ImportError:
        logger.warning(
            "bert-score not installed. Run: pip install bert-score\n"
            "Returning placeholder metrics."
        )
        return GenerationMetrics(
            bert_score_f1=-1.0,
            num_evaluated=0,
        )
    except Exception as exc:
        logger.error("BERTScore computation failed: %s", exc)
        raise
