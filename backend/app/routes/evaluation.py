"""Evaluation report retrieval and execution endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_container
from app.evaluation.evaluate import DEFAULT_REPORT_PATH, run_evaluation
from app.schemas.response_schema import EvaluationRunRequest
from app.security import require_admin_token

router = APIRouter(prefix="/api", tags=["Evaluation"])


@router.get("/evaluation", summary="Fetch the latest saved RAG evaluation report")
def get_evaluation_report() -> Dict[str, Any]:
    """Return the most recent evaluation results JSON saved on disk."""
    report_path = Path(DEFAULT_REPORT_PATH)
    if not report_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation report found yet. Trigger POST /api/evaluation/run first.",
        )
    return json.loads(report_path.read_text(encoding="utf-8"))


@router.post("/evaluation/run", summary="Execute the RAG evaluation suite")
def execute_evaluation(
    request: Optional[EvaluationRunRequest] = None,
    _: None = Depends(require_admin_token),
) -> Dict[str, Any]:
    """Run reproducible retrieval (and optional LLM answer) evaluation against the live store."""
    container = get_container()
    req = request or EvaluationRunRequest()
    return run_evaluation(
        settings=container.settings,
        retriever=container.retriever,
        llm_provider=container.llm_provider if req.run_llm_eval else None,
        run_llm_eval=req.run_llm_eval,
        top_k_override=req.top_k,
        save_report=True,
    )
