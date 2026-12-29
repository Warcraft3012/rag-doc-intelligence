#!/usr/bin/env python3
"""
scripts/run_eval.py

Measures search accuracy and speed and saves the report the app shows.

Usage:
    python scripts/run_eval.py
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.settings import get_settings
from src.components import build_components
from src.evaluation.runner import EvaluationRunner
from src.generation.checker import AnswerChecker

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Measure search accuracy and speed")
    parser.add_argument("--output", default=settings.eval_report_path)
    args = parser.parse_args()

    parts = build_components(settings)
    if parts.pipeline.bm25_index.corpus_size == 0:
        sys.exit("No documents yet. Run scripts/fetch_peps.py and scripts/run_ingest.py first.")

    # The app loads the checker only when there is an LLM; the test needs no LLM.
    checker = (
        AnswerChecker(parts.pipeline.embedder, settings.checker_model, settings.min_support)
        if settings.checker_model
        else None
    )
    report = EvaluationRunner(
        parts.retriever, settings.eval_dataset_path, settings.min_rerank_score, checker
    ).run()
    report["models"] = {
        "embedding": settings.embedding_model,
        "reranker": f"{settings.reranker_model} {settings.reranker_onnx_file}".strip(),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n{report['num_questions']} questions, {report['corpus_chunks']} chunks\n")
    print(f"{'':22}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'median':>10}")
    for name, m in report["modes"].items():
        print(
            f"{name:22}{m['hit@1']:8.1%}{m['hit@3']:8.1%}{m['hit@5']:8.1%}"
            f"{m['mrr']:8.3f}{m['median_ms']:8.0f}ms"
        )
    for name, key in (("Questions used to choose the cut-off", "refusal"), ("Fresh questions", "refusal_fresh")):
        r = report[key]
        print(
            f"\n{name}: refused {r['unanswerable_refused']} of {r['unanswerable_total']} the documents"
            f" can't answer, and wrongly refused {r['answerable_wrongly_refused']}"
            f" of {r['answerable_total']} they can."
        )
    if c := report.get("answer_check"):
        print(
            f"\nAnswer check: passed {c['pairs'] - len(c['true_wrongly_flagged'])} of {c['pairs']} true"
            f" sentences and flagged {c['pairs'] - len(c['altered_missed'])} of {c['pairs']} altered ones."
        )
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
