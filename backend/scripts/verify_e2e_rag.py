"""Verify Phase 2 & Phase 3 live FastAPI/RAG answers when GEMINI_API_KEY is configured."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.dependencies import build_service_container

PHASE_2_CASES: List[Dict[str, Any]] = [
    {
        "id": "P2-01",
        "question": "What is the minimum fixed deposit amount?",
        "expected_doc": "sample_1.pdf",
        "expected_tokens": ["1,000"],
        "expected_grounded": True,
    },
    {
        "id": "P2-02",
        "question": "What is the senior citizen FD rate for one year?",
        "expected_doc": "sample_1.pdf",
        "expected_tokens": ["8.00%"],
        "expected_grounded": True,
    },
    {
        "id": "P2-03",
        "question": "What happens when a UPI transaction fails after money is debited?",
        "expected_doc": "sample_2.pdf",
        "expected_tokens": ["T+2", "100"],
        "expected_grounded": True,
    },
    {
        "id": "P2-04",
        "question": "What cashback does the FinBase Neo credit card offer?",
        "expected_doc": "sample_3.pdf",
        "expected_tokens": ["1.0%", "fuel"],
        "expected_grounded": True,
    },
    {
        "id": "P2-05",
        "question": "What is the savings account interest rate up to ₹1 lakh?",
        "expected_doc": "sample_4.pdf",
        "expected_tokens": ["3.50%"],
        "expected_grounded": True,
    },
    {
        "id": "P2-06",
        "question": "What are the personal loan foreclosure charges within 24 months?",
        "expected_doc": "sample_5.pdf",
        "expected_tokens": ["3%", "6 months"],
        "expected_grounded": True,
    },
    {
        "id": "P2-07",
        "question": "Which documents are accepted for KYC?",
        "expected_doc": "sample_6.pdf",
        "expected_tokens": ["Aadhaar", "PAN", "Passport", "Driving License", "Voter ID"],
        "expected_grounded": True,
    },
    {
        "id": "P2-08",
        "question": "What documents are needed for Video KYC?",
        "expected_doc": "sample_6.pdf",
        "expected_tokens": ["PAN", "paper", "pen"],
        "expected_grounded": True,
    },
    {
        "id": "P2-09",
        "question": "What happens if a loan is foreclosed after completing 24 months?",
        "expected_doc": "sample_5.pdf",
        "expected_tokens": ["1.5%"],
        "expected_grounded": True,
    },
    {
        "id": "P2-10",
        "question": "Does FinBase offer a 30-year home loan?",
        "expected_doc": None,
        "expected_tokens": [],
        "expected_grounded": False,
    },
]


def _check_case(case: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    grounded = bool(payload.get("grounded"))
    answer = str(payload.get("answer", ""))
    sources = payload.get("sources", [])

    if not case["expected_grounded"]:
        passed = (grounded is False) and (len(sources) == 0)
        return {
            "id": case["id"],
            "question": case["question"],
            "passed": passed,
            "grounded": grounded,
            "sources_count": len(sources),
            "answer": answer,
        }

    doc_match = any(src.get("document") == case["expected_doc"] for src in sources)
    token_hits = {tok: (tok.lower() in answer.lower()) for tok in case["expected_tokens"]}
    passed = grounded and doc_match and all(token_hits.values())
    return {
        "id": case["id"],
        "question": case["question"],
        "passed": passed,
        "grounded": grounded,
        "expected_doc_cited": doc_match,
        "token_hits": token_hits,
        "sources": [
            {"document": s.get("document"), "page": s.get("page"), "section": s.get("section")}
            for s in sources
        ],
        "answer": answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 2 & 3 end-to-end RAG answers with live Gemini.")
    parser.add_argument("--api-url", default=None, help="Optional live FastAPI URL (e.g. http://127.0.0.1:8000)")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.gemini_api_key.strip() and not args.api_url:
        print(
            "ERROR: GEMINI_API_KEY is not configured in backend/.env or environment.\n"
            "Create backend/.env from backend/.env.example and set GEMINI_API_KEY before running live Gemini verification."
        )
        sys.exit(2)

    results: List[Dict[str, Any]] = []

    if args.api_url:
        base = args.api_url.rstrip("/")
        with httpx.Client(timeout=45.0) as client:
            for case in PHASE_2_CASES:
                resp = client.post(f"{base}/api/chat", json={"question": case["question"]})
                resp.raise_for_status()
                results.append(_check_case(case, resp.json()))

            # Phase 3 follow-up check
            t1 = client.post(
                f"{base}/api/chat",
                json={"question": "What is the FD interest rate for one year?", "conversation_id": "phase3_e2e"},
            ).json()
            t2 = client.post(
                f"{base}/api/chat",
                json={"question": "What about senior citizens?", "conversation_id": "phase3_e2e"},
            ).json()
    else:
        container = build_service_container(settings)
        for case in PHASE_2_CASES:
            res = container.rag_pipeline.answer_question(case["question"]).model_dump()
            results.append(_check_case(case, res))

        t1 = container.rag_pipeline.answer_question(
            "What is the FD interest rate for one year?", conversation_id="phase3_e2e"
        ).model_dump()
        t2 = container.rag_pipeline.answer_question(
            "What about senior citizens?", conversation_id="phase3_e2e"
        ).model_dump()

    p3_passed = (
        t1.get("grounded") is True
        and "7.50%" in t1.get("answer", "")
        and t2.get("grounded") is True
        and "8.00%" in t2.get("answer", "")
        and any(s.get("document") == "sample_1.pdf" for s in t2.get("sources", []))
    )

    summary = {
        "phase_2_passed": sum(1 for r in results if r["passed"]),
        "phase_2_total": len(results),
        "phase_2_results": results,
        "phase_3_followup_passed": p3_passed,
        "phase_3_turn_1": {"answer": t1.get("answer"), "sources": t1.get("sources")},
        "phase_3_turn_2": {
            "answer": t2.get("answer"),
            "rewritten_query": (t2.get("diagnostics") or {}).get("rewritten_query"),
            "sources": t2.get("sources"),
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["phase_2_passed"] != summary["phase_2_total"] or not p3_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
