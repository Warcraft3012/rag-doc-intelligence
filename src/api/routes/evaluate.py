"""
src/api/routes/evaluate.py
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request, HTTPException, BackgroundTasks
from src.api.schemas import EvaluateResponse
from src.evaluation.runner import EvaluationRunner

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("", response_model=EvaluateResponse)
async def evaluate(request: Request) -> EvaluateResponse:
    """
    Run the full evaluation pipeline over the ground-truth dataset.
    Returns retrieval metrics (Precision@K, NDCG) and generation BERTScore.

    Note: This is a blocking call that may take 1-3 minutes depending on dataset size.
    For production, wrap in a background task and poll for results.
    """
    state = request.app.state
    settings = state.settings

    try:
        runner = EvaluationRunner(
            hybrid_retriever=state.hybrid_retriever,
            generator=state.generator,
            eval_dataset_path=settings.eval_dataset_path,
            k_values=settings.eval_k_values,
        )
        report = runner.run(output_path="results/latest_eval.json")
        return EvaluateResponse(**report.to_dict())
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Eval dataset not found at {settings.eval_dataset_path}. "
                   "Generate it with: python scripts/generate_eval_dataset.py",
        )
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
