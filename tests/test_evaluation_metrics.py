"""Regression tests for evaluation metrics (Indian currency units, echoes, percentages, NDCG)."""

from typing import List, Optional

from app.config import Settings
from app.evaluation.evaluate import evaluate_end_to_end_llm
from app.evaluation.metrics import (
    context_precision_at_k,
    context_recall_at_k,
    hit_rate_at_k,
    keyword_coverage,
    ndcg_at_k,
    numeric_groundedness,
)
from app.services.llm_service import BaseLLMProvider, LLMRateLimitError
from app.services.retriever import RetrievalResult, RetrievedChunk


def test_numeric_groundedness_handles_lakh_and_crore_normalization():
    ctx = ["FinBase Metal fee waived at ₹5L annual spend. UPI limit is ₹1,00,000."]
    ans_1 = "The Metal card waiver applies at ₹5,00,000 spend, and UPI daily cap is ₹1 lakh."
    res_1 = numeric_groundedness(ans_1, ctx, question="What is the limit in lakhs?")
    assert res_1["unsupported_numbers"] == []
    assert res_1["grounded_ratio"] == 1.0

    # Reverse: PDF states full number, answer states shorthand lakh
    ctx_2 = ["Incremental daily balances above ₹10,00,000 earn 7.00% p.a."]
    res_2 = numeric_groundedness("Balances above ₹10L earn 7.0% p.a.", ctx_2)
    assert res_2["unsupported_numbers"] == []
    assert res_2["grounded_ratio"] == 1.0


def test_numeric_groundedness_exempts_negated_question_echo_only_not_false_claims():
    ctx = ["Outward UPI is capped at ₹5,000 for 24 hours after PIN reset."]
    question = "I reset my PIN 1 hour ago — can I send ₹50,000 today?"

    # Proper correction repeating question figure inside negation must pass cleanly
    good_ans = "No, you cannot immediately send ₹50,000; outward UPI is capped at ₹5,000 for 24 hours."
    res_good = numeric_groundedness(good_ans, ctx, question=question)
    assert res_good["unsupported_numbers"] == []
    assert res_good["grounded_ratio"] == 1.0

    # Hallucinated affirmation without negation must STILL be flagged as unsupported!
    bad_ans = "Yes, your limit is ₹50,000 immediately after PIN reset."
    res_bad = numeric_groundedness(bad_ans, ctx, question=question)
    assert "50,000" in res_bad["unsupported_numbers"]
    assert res_bad["grounded_ratio"] < 1.0


def test_keyword_coverage_normalizes_percentages_and_indian_units():
    ans = "The savings limit is ₹1 lakh per day and Neo earns 1% cashback."
    assert keyword_coverage(ans, ["1,00,000", "1.0%"]) == 1.0
    assert keyword_coverage("Foreclosure incurs 3%.", ["3%", "24 months"]) == 0.5


def test_retrieval_ranking_metrics():
    assert hit_rate_at_k(["sample_2.pdf", "sample_1.pdf"], ["sample_1.pdf"], k=2) == 1.0
    assert context_precision_at_k([1, 0, 1, 0], k=4) == (1.0 + 2 / 3) / 2
    assert ndcg_at_k([1.0, 0.5, 0.0, 0.0], k=4) == 1.0
    items = [
        {"document": "sample_1.pdf", "section": "Section 1: FD Tenures", "text": "rate 7.50%"},
        {"document": "sample_4.pdf", "section": "Section 2: Savings Slabs", "text": "7.00%"},
    ]
    assert context_recall_at_k(items, ["sample_1.pdf", "sample_4.pdf"], ["Section 1", "Section 2"], k=2) == 1.0


def test_evaluate_end_to_end_excludes_429_and_503_failures_from_success_metrics(monkeypatch):
    monkeypatch.setattr("app.evaluation.evaluate.time.sleep", lambda *_: None)

    chunk = RetrievedChunk(
        chunk_id="sample_1.pdf::p01::c0001",
        text="Minimum digital Fixed Deposit amount is ₹1,000 per booking.",
        metadata={
            "source_filename": "sample_1.pdf",
            "document_category": "Fixed Deposits & Wealth",
            "document_code": "FB-POL-FDW-2026-V3",
            "effective_date": "October 1, 2026",
            "section_title": "Section 1: Fixed Deposit Rules",
            "page_number": 1,
            "policy_reference": "Section 1",
        },
        semantic_score=0.82,
        lexical_score=0.75,
        relevance_score=0.85,
    )

    class _EmbStub:
        @staticmethod
        def embed_query(text: str) -> List[float]:
            _ = text
            return [1.0, 0.0, 0.0]

    class _RetrieverStub:
        embedding_service = _EmbStub()

        @staticmethod
        def retrieve(query: str, top_k: Optional[int] = None, category_filter: Optional[str] = None) -> RetrievalResult:
            _ = (top_k, category_filter)
            return RetrievalResult(
                query=query,
                chunks=[chunk],
                sufficient_context=True,
                top_semantic_score=0.82,
                top_relevance_score=0.85,
                chunks_considered=1,
                retrieval_latency_ms=3.0,
            )

    class _PartiallyFailingLLM(BaseLLMProvider):
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.reset_telemetry()
            self.calls = 0

        def is_configured(self) -> bool:
            return True

        def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
            _ = (system_prompt, user_prompt)
            self.calls += 1
            self._telemetry["api_attempts"] += 1
            if self.calls == 1:
                self._telemetry["successful_requests"] += 1
                return "Minimum FD amount is ₹1,000 per booking."
            self._telemetry["rate_limit_429_errors"] += 1
            self._telemetry["failed_requests"] += 1
            raise LLMRateLimitError("Quota exceeded", retry_after_seconds=2)

    dataset = [
        {
            "id": "q_ok",
            "question": "Minimum FD amount?",
            "expected_answer": "Minimum deposit is ₹1,000.",
            "expected_sources": ["sample_1.pdf"],
            "expected_numbers": ["1,000"],
            "expected_conditions": [],
            "expected_abstention": False,
        },
        {
            "id": "q_429",
            "question": "Senior citizen FD rate?",
            "expected_answer": "8.00% p.a.",
            "expected_sources": ["sample_1.pdf"],
            "expected_numbers": ["8.00%"],
            "expected_conditions": [],
            "expected_abstention": False,
        },
    ]

    llm = _PartiallyFailingLLM()
    res = evaluate_end_to_end_llm(
        dataset=dataset,
        settings=Settings(gemini_api_key="dummy"),
        retriever=_RetrieverStub(),
        llm_provider=llm,
        top_k=4,
        delay_seconds=0.0,
    )
    assert res["total_dataset_questions"] == 2
    assert res["evaluated_questions_count"] == 1
    assert res["api_failures_excluded_count"] == 1
    assert res["citation_accuracy"] == 1.0
    assert res["abstention_accuracy"] == 1.0
    assert res["api_telemetry"]["failed_429_questions"] == 1
    assert res["api_telemetry"]["outer_eval_retries"] == 2
    assert res["per_question"][1]["llm_status"] == "failed_429_quota"
    assert res["per_question"][1]["excluded_from_success_metrics"] is True
