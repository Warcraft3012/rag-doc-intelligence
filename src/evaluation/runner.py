"""
src/evaluation/runner.py

Full evaluation pipeline:
  1. Load ground-truth Q&A dataset
  2. Run retrieval for each query (baseline cosine-only vs hybrid+rerank)
  3. Compute Precision@K, NDCG@K, MRR for both systems
  4. Run generation and compute BERTScore
  5. Measure end-to-end latency
  6. Output comparison report
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.evaluation.metrics import (
    GenerationMetrics,
    RetrievalMetrics,
    aggregate_retrieval_metrics,
    compute_bert_score,
)
from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class EvalQuery:
    query_id: str
    question: str
    relevant_chunk_ids: list[str]        # ground-truth chunk ids
    reference_answer: str                # gold answer for BERTScore


@dataclass
class EvalReport:
    baseline_retrieval: RetrievalMetrics    # dense-only (no rerank)
    hybrid_retrieval: RetrievalMetrics      # BM25 + dense + rerank
    generation: GenerationMetrics
    avg_latency_ms: float
    p95_latency_ms: float
    k_values: list[int]
    num_queries: int
    timestamp: str

    def delta_summary(self) -> dict[str, Any]:
        """Show improvement of hybrid over baseline."""
        deltas: dict[str, Any] = {}
        for k in self.k_values:
            base_p = self.baseline_retrieval.precision_at_k.get(k, 0)
            hyb_p = self.hybrid_retrieval.precision_at_k.get(k, 0)
            base_n = self.baseline_retrieval.ndcg_at_k.get(k, 0)
            hyb_n = self.hybrid_retrieval.ndcg_at_k.get(k, 0)

            deltas[f"precision@{k}"] = {
                "baseline": round(base_p, 4),
                "hybrid": round(hyb_p, 4),
                "delta": round(hyb_p - base_p, 4),
                "pct_gain": round((hyb_p - base_p) / base_p * 100, 1) if base_p > 0 else 0,
            }
            deltas[f"ndcg@{k}"] = {
                "baseline": round(base_n, 4),
                "hybrid": round(hyb_n, 4),
                "delta": round(hyb_n - base_n, 4),
                "pct_gain": round((hyb_n - base_n) / base_n * 100, 1) if base_n > 0 else 0,
            }

        return deltas

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_retrieval": self.baseline_retrieval.summary(),
            "hybrid_retrieval": self.hybrid_retrieval.summary(),
            "generation": self.generation.summary(),
            "latency": {
                "avg_ms": round(self.avg_latency_ms, 1),
                "p95_ms": round(self.p95_latency_ms, 1),
            },
            "delta": self.delta_summary(),
            "metadata": {
                "k_values": self.k_values,
                "num_queries": self.num_queries,
                "timestamp": self.timestamp,
            },
        }


class EvaluationRunner:
    """
    Runs the full retrieval + generation evaluation pipeline.

    Parameters
    ----------
    hybrid_retriever  : Configured HybridRetriever (BM25 + dense + reranker).
    generator         : RAGGenerator for answer generation.
    eval_dataset_path : Path to JSON file with EvalQuery records.
    k_values          : K values for retrieval metrics.
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        generator: Any,  # RAGGenerator
        eval_dataset_path: str = "data/eval_dataset.json",
        k_values: list[int] = None,
    ):
        self.retriever = hybrid_retriever
        self.generator = generator
        self.eval_path = Path(eval_dataset_path)
        self.k_values = k_values or [1, 3, 5]

    def load_dataset(self) -> list[EvalQuery]:
        with open(self.eval_path, "r") as f:
            raw = json.load(f)
        return [EvalQuery(**item) for item in raw]

    def run(self, output_path: str | None = None) -> EvalReport:
        """
        Execute the full evaluation and return an EvalReport.

        Parameters
        ----------
        output_path : If provided, write the report JSON to this path.
        """
        import datetime

        queries = self.load_dataset()
        logger.info("Running eval on %d queries, k=%s", len(queries), self.k_values)

        baseline_retrieved_ids: list[list[str]] = []
        hybrid_retrieved_ids: list[list[str]] = []
        relevant_ids_list: list[set[str]] = []

        generated_answers: list[str] = []
        reference_answers: list[str] = []
        latencies: list[float] = []

        max_k = max(self.k_values)

        for q in queries:
            relevant_ids_list.append(set(q.relevant_chunk_ids))

            # ── Baseline: dense only, no reranking ────────────────────────────
            baseline_results, _ = self.retriever.retrieve(
                q.question, top_k=max_k, use_reranking=False
            )
            baseline_retrieved_ids.append([r.chunk_id for r in baseline_results])

            # ── Hybrid: BM25 + dense + reranking ─────────────────────────────
            t0 = time.perf_counter()
            hybrid_results, debug = self.retriever.retrieve(
                q.question, top_k=max_k, use_reranking=True
            )
            hybrid_retrieved_ids.append([r.chunk_id for r in hybrid_results])

            # ── Generation ────────────────────────────────────────────────────
            try:
                gen_result = self.generator.generate(
                    question=q.question,
                    retrieved_chunks=hybrid_results[:5],
                )
                generated_answers.append(gen_result.answer)
                reference_answers.append(q.reference_answer)
            except Exception as exc:
                logger.warning("Generation failed for query %s: %s", q.query_id, exc)
                generated_answers.append("")
                reference_answers.append(q.reference_answer)

            latencies.append((time.perf_counter() - t0) * 1000)

        # ── Compute metrics ───────────────────────────────────────────────────
        baseline_metrics = aggregate_retrieval_metrics(
            baseline_retrieved_ids, relevant_ids_list, self.k_values
        )
        hybrid_metrics = aggregate_retrieval_metrics(
            hybrid_retrieved_ids, relevant_ids_list, self.k_values
        )

        gen_metrics = compute_bert_score(
            [a for a in generated_answers if a],
            [r for a, r in zip(generated_answers, reference_answers) if a],
        )

        import numpy as np

        report = EvalReport(
            baseline_retrieval=baseline_metrics,
            hybrid_retrieval=hybrid_metrics,
            generation=gen_metrics,
            avg_latency_ms=float(np.mean(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            k_values=self.k_values,
            num_queries=len(queries),
            timestamp=datetime.datetime.utcnow().isoformat(),
        )

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(report.to_dict(), f, indent=2)
            logger.info("Eval report written to %s", output_path)

        return report
