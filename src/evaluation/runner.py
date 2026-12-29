"""
src/evaluation/runner.py

Runs every question through five versions of the search, so each step has to
prove that it helps, then asks questions the documents cannot answer, to check
that the system says so.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import evidence_rank, hit_rate_at_k, mean_reciprocal_rank
from src.generation.checker import AnswerChecker
from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

K_VALUES = (1, 3, 5)


class EvaluationRunner:
    def __init__(
        self,
        retriever: HybridRetriever,
        dataset_path: str,
        min_rerank_score: float,
        checker: AnswerChecker | None = None,
    ):
        self.retriever = retriever
        self.dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        self.min_rerank_score = min_rerank_score
        self.checker = checker

    def run(self) -> dict[str, Any]:
        r, k = self.retriever, max(K_VALUES)
        modes: dict[str, Callable[[str], list[Any]]] = {
            "Meaning search only": lambda q: r.dense_retriever.search(q, top_k=k),
            "Keyword search only": lambda q: r.bm25_index.search(q, top_k=k),
            "Keyword + reranking": lambda q: self._keyword_reranked(q, k),
            "Both combined": lambda q: r.retrieve(q, top_k=k, use_reranking=False)[0],
            "Both + reranking": lambda q: r.retrieve(q, top_k=k)[0],
        }
        questions = self.dataset["answerable"]
        report: dict[str, Any] = {
            "num_questions": len(questions),
            "corpus_chunks": r.bm25_index.corpus_size,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "modes": {},
        }
        best_scores: list[float] = []
        for name, search in modes.items():
            search(questions[0]["question"])  # warm up, so loading time is not counted
            ranks, times = [], []
            for item in questions:
                t0 = time.perf_counter()
                results = search(item["question"])
                times.append((time.perf_counter() - t0) * 1000)
                ranks.append(evidence_rank([x.text for x in results], item["evidence"]))
                if name == "Both + reranking":
                    best_scores.append(results[0].score if results else 0.0)
            report["modes"][name] = {
                **{f"hit@{n}": round(hit_rate_at_k(ranks, n), 4) for n in K_VALUES},
                "mrr": round(mean_reciprocal_rank(ranks), 4),
                "median_ms": round(float(np.median(times)), 1),
                "p95_ms": round(float(np.percentile(times, 95)), 1),
            }
            logger.info("%s: %s", name, report["modes"][name])

        report["refusal"] = {
            "min_rerank_score": self.min_rerank_score,
            **self._refusal(best_scores, self.dataset["unanswerable"]),
        }
        # The cut-off was chosen on the questions above, so only these test it fairly.
        fresh = [self._best_score(q["question"]) for q in self.dataset["fresh_answerable"]]
        report["refusal_fresh"] = self._refusal(fresh, self.dataset["fresh_unanswerable"])
        if self.checker:
            report["answer_check"] = self._answer_check(self.checker)
        return report

    def _keyword_reranked(self, question: str, k: int) -> list[Any]:
        r = self.retriever
        if r.reranker is None:
            return []
        found = r.bm25_index.search(question, top_k=r.rerank_k)
        return r.reranker.rerank(question, [vars(x) for x in found], top_k=k)

    def _best_score(self, question: str) -> float:
        found = self.retriever.retrieve(question, top_k=max(K_VALUES))[0]
        return found[0].score if found else 0.0

    def _refusal(self, answerable: list[float], off_topic_questions: list[str]) -> dict[str, Any]:
        off_topic = [self._best_score(q) for q in off_topic_questions]
        return {
            "unanswerable_refused": sum(s < self.min_rerank_score for s in off_topic),
            "unanswerable_total": len(off_topic),
            "answerable_wrongly_refused": sum(s < self.min_rerank_score for s in answerable),
            "answerable_total": len(answerable),
            "unanswerable_scores": sorted(round(s, 3) for s in off_topic),
            "lowest_answerable_scores": sorted(round(s, 3) for s in answerable)[:10],
        }

    def _answer_check(self, checker: AnswerChecker) -> dict[str, Any]:
        """Each true statement and its altered twin, against the passages the app would use."""
        missed, false_alarms = [], []
        for item in self.dataset["statements"]:
            found = self.retriever.retrieve(item["true"], doc_id=item["doc_id"])[0]
            passages = [x.to_citation()["excerpt"] for x in found]
            if not all(c.supported for c in checker.check(item["true"], passages)):
                false_alarms.append(item["true"])
            if all(c.supported for c in checker.check(item["altered"], passages)):
                missed.append(item["altered"])
        return {
            "pairs": len(self.dataset["statements"]),
            "true_wrongly_flagged": false_alarms,
            "altered_missed": missed,
        }
