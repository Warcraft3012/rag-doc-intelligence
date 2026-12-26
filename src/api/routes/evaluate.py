"""
src/api/routes/evaluate.py
"""

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("")
def evaluate(request: Request) -> dict[str, Any]:
    """
    The latest saved accuracy report. Made by scripts/run_eval.py rather than here:
    it takes minutes of full CPU, which no visitor should be able to trigger.
    """
    path = Path(request.app.state.settings.eval_report_path)
    if not path.exists():
        raise HTTPException(404, "No accuracy report yet. Run: python scripts/run_eval.py")
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report
