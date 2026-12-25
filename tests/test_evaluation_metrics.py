"""Regression tests for evaluation metrics (Indian currency units, echoes, percentages, NDCG)."""

from app.evaluation.metrics import (
    context_precision_at_k,
    context_recall_at_k,
    hit_rate_at_k,
    keyword_coverage,
    ndcg_at_k,
    numeric_groundedness,
)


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
