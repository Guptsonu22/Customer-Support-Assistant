"""Text preprocessing, symbol normalization, and metadata extraction for FinBase PDFs."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, Optional

DOCUMENT_CATEGORY_MAP: Dict[str, str] = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "UPI & Payments",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC & Security",
}

_TOC_ANCHOR_RE = re.compile(
    r"^\s*[•\-*]?\s*\[Section\s+[^\]]+\]\(#section-\d+\)\s*$",
    re.MULTILINE,
)
_TOC_HEADER_RE = re.compile(r"^\s*Table of Contents\s*$", re.MULTILINE)
_PAGE_NUMBER_RE = re.compile(r"^\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE | re.MULTILINE)
_CORRUPT_RUPEE_RE = re.compile(r"(?<![A-Za-z0-9])I(?=\d)")

_POLICY_REF_PATTERNS = [
    re.compile(r"\bClause\s+[A-Z]+-[A-Z]+-\d+\b"),
    re.compile(r"\bFB-[A-Z0-9-]+-\d+\b"),
    re.compile(r"\b(?:PAY-ERR|CC-SEC|SAV-OPS|MET-PL|PL-MICRO|PL-CORE|PL-PRIME|PL-EXECUTIVE)(?:-\d+)?\b"),
    re.compile(r"\bSection\s+\d+(?:\.\d+)?\b"),
]

_CANONICAL_STRIP_PATTERNS = [
    re.compile(r"\bQ\d{3}:"),
    re.compile(r"\((?:Wealth product query|Payment incident case|Card operational case|Operational inquiry|Operational case|Security case)\s+\d+\)", re.IGNORECASE),
    re.compile(r"\b(?:WLTH-POL|WLTH-SEBI|WLT-CAT|PAY-SOP|PAY-REC|CC-RULE|CC-BILL|SAV-RULE|SAV-AUD|SAV-CAT|PL-REG|PL-VAL|SEC-POL|SEC-LOG|KYC-SEC-DIR|PAY-ERR|CC-SEC|SAV-OPS|MET-PL)-\d+\b"),
    re.compile(r"\bFB-[A-Z-]+-\d+\b"),
    re.compile(r"\b(?:Guideline|Protocol|Rule|Clause|Standard)\s+\d+\.\d+\b"),
    re.compile(r"\bSection\s+\d+\b"),
    re.compile(r"\b(?:node|Risk Level|PL-0)\s*\d+\b", re.IGNORECASE),
]


def normalize_financial_symbols(text: str) -> str:
    """Normalize corrupted currency markers and whitespace while keeping financial tokens intact."""
    if not text:
        return ""
    cleaned = text.replace("\u00a0", " ").replace("\x7f", "•")
    # In the FinBase PDFs, the Rupee symbol was encoded via ZapfDingbats 'n' which
    # PyMuPDF/pdfminer extracts as 'I' directly preceding digits (e.g. I1,000).
    cleaned = _CORRUPT_RUPEE_RE.sub("₹", cleaned)
    return cleaned


def clean_page_text(text: str) -> str:
    """Remove Table-of-Contents anchor noise and excess whitespace without dropping policy facts."""
    normalized = normalize_financial_symbols(text)
    normalized = _TOC_ANCHOR_RE.sub("", normalized)
    normalized = _TOC_HEADER_RE.sub("", normalized)
    normalized = _PAGE_NUMBER_RE.sub("", normalized)

    lines = [re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in normalized.splitlines()]
    # Join broken soft wraps? Keep structure intact, collapse >2 blank lines
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def compute_sha256(file_bytes: bytes) -> str:
    """Return hex SHA-256 digest for document change detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def extract_document_metadata(
    page1_raw_text: str,
    source_filename: str,
    document_hash: str,
    page_count: int,
) -> Dict[str, str | int]:
    """Parse title, document code, effective date, and issuing authority from page 1."""
    text = normalize_financial_symbols(page1_raw_text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    title_lines = []
    for line in lines:
        if line.startswith("Document Code:") or line.startswith("Effective Date:"):
            break
        title_lines.append(line)
    title = " ".join(title_lines) if title_lines else source_filename

    doc_code_match = re.search(r"Document Code:\s*(.+)", text)
    eff_date_match = re.search(r"Effective Date:\s*(.+)", text)
    authority_match = re.search(r"Issuing Authority:\s*(.+)", text)
    classification_match = re.search(r"Classification:\s*(.+)", text)

    return {
        "source_filename": source_filename,
        "document_category": DOCUMENT_CATEGORY_MAP.get(source_filename, "General Financial Policy"),
        "title": title,
        "document_code": doc_code_match.group(1).strip() if doc_code_match else "",
        "effective_date": eff_date_match.group(1).strip() if eff_date_match else "",
        "issuing_authority": authority_match.group(1).strip() if authority_match else "",
        "classification": classification_match.group(1).strip() if classification_match else "",
        "document_hash": document_hash,
        "page_count": page_count,
    }


def extract_policy_reference(text: str) -> Optional[str]:
    """Extract the most specific policy/clause identifier present in a chunk."""
    for pattern in _POLICY_REF_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0).strip()
    return None


def compute_canonical_signature(text: str) -> str:
    """Compute a normalized signature to detect near-duplicate recurring FAQ/standard templates."""
    canonical = text
    for pattern in _CANONICAL_STRIP_PATTERNS:
        canonical = pattern.sub(" ", canonical)
    canonical = re.sub(r"\b(?:Section\s+\d+:\s*[^\n]+)\b", " ", canonical)
    canonical = re.sub(r"\s+", " ", canonical).strip().lower()
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]
