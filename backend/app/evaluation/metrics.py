"""Reproducible retrieval, answer-quality, and operational evaluation metrics."""

from __future__ import annotations

import re
from typing import Any, Dict, Sequence

_NUMERIC_CLAIM_RE = re.compile(
    r"(?:₹\s*)?\d[\d,]*(?:\.\d+)?%?(?:\s*(?:days?|months?|years?|p\.a\.|lakh|lakhs|cr|times|x))?",
    re.IGNORECASE,
)


def precision_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> float:
    """Fraction of top-K retrieved chunks whose source filename is in expected_sources."""
    if not expected_sources or k <= 0:
        return 0.0
    top = list(retrieved_sources)[:k]
    if not top:
        return 0.0
    hits = sum(1 for src in top if src in expected_sources)
    return hits / len(top)


def recall_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> float:
    """Fraction of expected source documents present in top-K retrieved chunks."""
    if not expected_sources or k <= 0:
        return 0.0
    top_set = set(list(retrieved_sources)[:k])
    matched = sum(1 for exp in expected_sources if exp in top_set)
    return matched / len(expected_sources)


def reciprocal_rank(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> float:
    """Reciprocal rank (1/rank) of first chunk matching an expected source within top-K."""
    if not expected_sources or k <= 0:
        return 0.0
    for idx, src in enumerate(list(retrieved_sources)[:k], 1):
        if src in expected_sources:
            return 1.0 / idx
    return 0.0


def section_hit_at_k(
    retrieved_items: Sequence[Dict[str, Any]],
    expected_sources: Sequence[str],
    expected_sections: Sequence[str],
    k: int,
) -> float:
    """Return 1.0 if any top-K chunk matches both an expected source and expected section keyword."""
    if not expected_sources:
        return 0.0
    if not expected_sections:
        return 1.0 if any(item.get("document") in expected_sources for item in retrieved_items[:k]) else 0.0

    for item in list(retrieved_items)[:k]:
        if item.get("document") not in expected_sources:
            continue
        sec_text = str(item.get("section", "")).lower()
        chunk_text = str(item.get("text", "")).lower()
        if any(exp.lower() in sec_text or exp.lower() in chunk_text for exp in expected_sections):
            return 1.0
    return 0.0


def keyword_coverage(text: str, required_tokens: Sequence[str]) -> float:
    """Automated check for exact preservation of required financial figures or conditions."""
    if not required_tokens:
        return 1.0
    lowered = text.lower()
    hits = sum(1 for tok in required_tokens if tok.lower() in lowered)
    return hits / len(required_tokens)


def extract_numeric_tokens(text: str) -> Sequence[str]:
    """Extract normalized numeric tokens (amounts, percentages, periods) from generated prose."""
    raw = re.findall(r"\d[\d,]*(?:\.\d+)?%?", text)
    return [tok.strip() for tok in raw if tok.strip()]


def numeric_groundedness(answer: str, retrieved_texts: Sequence[str]) -> Dict[str, Any]:
    """Check whether numeric figures stated in the LLM answer are supported in retrieved context."""
    answer_nums = extract_numeric_tokens(answer)
    if not answer_nums:
        return {"grounded_ratio": 1.0, "unsupported_numbers": []}

    combined = "\n".join(retrieved_texts)
    # Also normalize comma-stripped comparisons (e.g. ₹100,000 vs ₹1,00,000)
    combined_plain = combined.replace(",", "")
    unsupported = []
    for num in answer_nums:
        num_plain = num.replace(",", "")
        # Allow basic ordinal references like "1", "2", "3" from bulleted lists or section refs
        if num in {"1", "2", "3", "4", "5", "6"} and (num in combined or f"{num}." in answer):
            continue
        if num not in combined and num_plain not in combined_plain:
            unsupported.append(num)

    grounded_ratio = max(0.0, (len(answer_nums) - len(unsupported)) / len(answer_nums))
    return {"grounded_ratio": round(grounded_ratio, 4), "unsupported_numbers": unsupported}


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
