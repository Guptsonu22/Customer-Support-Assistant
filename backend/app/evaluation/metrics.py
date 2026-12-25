"""Reproducible retrieval, answer-quality, and operational evaluation metrics."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Set

_INDIAN_UNIT_RE = re.compile(
    r"(?:₹\s*)?(\d+(?:,\d+)*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr\b|l\b)",
    re.IGNORECASE,
)
_PCT_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_NEGATION_OR_PREMISE_RE = re.compile(
    r"\b(?:no|not|cannot|can't|couldn't|instead of|rather than|unable|prohibited|forbidden|exceeding|if you|whether|asking)\b",
    re.IGNORECASE,
)


def expand_indian_currency_units(text: str) -> str:
    """Append canonical numeric equivalents for Indian units (e.g. '₹1.2L' -> '120000', '1 lakh' -> '100000')."""
    if not text:
        return ""
    expansions: List[str] = []
    for match in _INDIAN_UNIT_RE.finditer(text):
        raw_num = match.group(1).replace(",", "")
        unit = match.group(2).lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        mult = 10_000_000 if unit.startswith("cr") else 100_000
        scaled = val * mult
        if scaled.is_integer():
            expansions.append(str(int(scaled)))
        else:
            expansions.append(f"{scaled:g}")
    return f"{text} {' '.join(expansions)}" if expansions else text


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


def hit_rate_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> float:
    """Return 1.0 if at least one expected source document appears within top-K retrieved chunks."""
    if not expected_sources or k <= 0:
        return 0.0
    top_set = set(list(retrieved_sources)[:k])
    return 1.0 if any(exp in top_set for exp in expected_sources) else 0.0


def reciprocal_rank(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> float:
    """Reciprocal rank (1/rank) of first chunk matching an expected source within top-K."""
    if not expected_sources or k <= 0:
        return 0.0
    for idx, src in enumerate(list(retrieved_sources)[:k], 1):
        if src in expected_sources:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(graded_relevances: Sequence[float], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@K) given graded relevance scores."""
    if k <= 0 or not graded_relevances:
        return 0.0
    actual = list(graded_relevances)[:k]
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(actual))
    ideal = sorted(graded_relevances, reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def context_precision_at_k(binary_relevances: Sequence[int], k: int) -> float:
    """Compute rank-weighted Average Precision (Context Precision) over top-K binary relevances."""
    if k <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for idx, rel in enumerate(list(binary_relevances)[:k], 1):
        if rel > 0:
            hits += 1
            precision_sum += hits / idx
    return (precision_sum / hits) if hits > 0 else 0.0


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


def context_recall_at_k(
    retrieved_items: Sequence[Dict[str, Any]],
    expected_sources: Sequence[str],
    expected_sections: Sequence[str],
    k: int,
) -> float:
    """Compute proxy Context Recall balancing expected source document and expected section coverage."""
    if not expected_sources:
        return 0.0
    top = list(retrieved_items)[:k]
    doc_rec = recall_at_k([str(it.get("document", "")) for it in top], expected_sources, k)
    if not expected_sections:
        return doc_rec
    matched_sections = set()
    for it in top:
        if it.get("document") not in expected_sources:
            continue
        sec_lower = str(it.get("section", "")).lower()
        txt_lower = str(it.get("text", "")).lower()
        for exp_sec in expected_sections:
            if exp_sec.lower() in sec_lower or exp_sec.lower() in txt_lower:
                matched_sections.add(exp_sec)
    sec_rec = len(matched_sections) / len(expected_sections)
    return 0.5 * doc_rec + 0.5 * sec_rec


def keyword_coverage(text: str, required_tokens: Sequence[str]) -> float:
    """Check preservation of financial figures, percentages, and condition clauses with unit normalization."""
    if not required_tokens:
        return 1.0
    lowered = text.lower()
    expanded_plain = expand_indian_currency_units(text).lower().replace(",", "")
    pct_floats_in_text: Set[float] = {float(m) for m in _PCT_TOKEN_RE.findall(text)}

    hits = 0
    for tok in required_tokens:
        tok_low = tok.lower()
        if tok_low in lowered:
            hits += 1
            continue
        tok_expanded_plain = expand_indian_currency_units(tok).lower().replace(",", "")
        if any(part and part in expanded_plain for part in tok_expanded_plain.split()):
            # Avoid partial numeric matches like '1' matching '10' by matching standalone expanded numeric value
            tok_num_only = tok_expanded_plain.split()[-1]
            if re.search(rf"(?<!\d){re.escape(tok_num_only)}(?!\d)", expanded_plain):
                hits += 1
                continue
        pct_match = _PCT_TOKEN_RE.fullmatch(tok.strip())
        if pct_match and float(pct_match.group(1)) in pct_floats_in_text:
            hits += 1
            continue
    return hits / len(required_tokens)


def extract_numeric_tokens(text: str) -> Sequence[str]:
    """Extract numeric expressions (amounts with optional lakh/cr unit or percentages) from text."""
    # Capture compound Indian units as single numeric expressions (e.g. '1 lakh', '5L', '1.5%', '1,00,000')
    pattern = r"\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|lacs?|crores?|cr\b|l\b)|%)?"
    raw = re.findall(pattern, text, flags=re.IGNORECASE)
    return [tok.strip() for tok in raw if tok.strip()]


def _extract_comparable_floats(text: str) -> Set[float]:
    expanded = expand_indian_currency_units(text).replace(",", "")
    vals: Set[float] = set()
    for match in re.findall(r"\d+(?:\.\d+)?", expanded):
        try:
            vals.add(float(match))
        except ValueError:
            continue
    return vals


def numeric_groundedness(
    answer: str,
    retrieved_texts: Sequence[str],
    question: str = "",
) -> Dict[str, Any]:
    """Check whether numeric claims in the LLM answer trace to context (handling Indian units & negated question echoes)."""
    answer_nums = extract_numeric_tokens(answer)
    if not answer_nums:
        return {"grounded_ratio": 1.0, "unsupported_numbers": []}

    combined = "\n".join(retrieved_texts)
    combined_expanded = expand_indian_currency_units(combined)
    combined_plain = combined_expanded.replace(",", "")
    context_floats = _extract_comparable_floats(combined)
    context_pcts: Set[float] = {float(m) for m in _PCT_TOKEN_RE.findall(combined)}

    question_floats = _extract_comparable_floats(question) if question else set()
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)

    unsupported: List[str] = []
    for num in answer_nums:
        num_expanded = expand_indian_currency_units(num)
        num_plain = num_expanded.replace(",", "")

        # Allow structural list/step ordinals like "1.", "2."
        if num in {"1", "2", "3", "4", "5", "6"} and (num in combined or f"{num}." in answer):
            continue

        # Direct string or comma-stripped match
        if num in combined or any(part in combined_plain for part in num_plain.split() if part):
            # Verify full token boundary when checking numeric parts
            tok_parts = [p for p in num_plain.split() if p]
            last_part = tok_parts[-1]
            if num in combined or re.search(rf"(?<!\d){re.escape(last_part)}(?!\d)", combined_plain):
                continue

        # Numeric float equivalence for units (e.g. '₹1 lakh' <-> '1,00,000', '5,00,000' <-> '5L') and percentages ('7.5%' <-> '7.50%')
        if num.endswith("%"):
            try:
                if float(num[:-1]) in context_pcts:
                    continue
            except ValueError:
                pass
        else:
            num_floats = _extract_comparable_floats(num)
            if num_floats and num_floats.intersection(context_floats):
                continue

        # Exempt user-question premise values ONLY when appearing inside a refutation/echo sentence
        num_floats = _extract_comparable_floats(num)
        if question_floats and num_floats.intersection(question_floats):
            echoed_in_negation = any(
                num.lower() in sent.lower() and _NEGATION_OR_PREMISE_RE.search(sent)
                for sent in sentences
            )
            if echoed_in_negation:
                continue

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
