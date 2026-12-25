"""Tests for financial symbol normalization, TOC cleaning, and metadata parsing."""

from app.services.preprocessing import (
    clean_page_text,
    compute_canonical_signature,
    extract_document_metadata,
    extract_policy_reference,
    normalize_financial_symbols,
)


def test_normalize_financial_symbols_repairs_corrupted_rupee_without_false_positives():
    raw = "Minimum FD is I1,000 up to I50,00,000. ISO 27001 Tier I compliance. I am eligible for T+2."
    cleaned = normalize_financial_symbols(raw)
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "ISO 27001" in cleaned
    assert "Tier I" in cleaned
    assert "I am eligible" in cleaned
    assert "T+2" in cleaned


def test_clean_page_text_strips_toc_anchors_preserves_financial_terms():
    raw = (
        "Table of Contents\n"
        "• [Section 1: Wealth Management Clause 1](#section-1)\n"
        "Section 1: Fixed Deposit Tenures\n"
        "Minimum deposit of I1,000 at 7.50% p.a. (18% GST extra).\n"
    )
    cleaned = clean_page_text(raw)
    assert "Table of Contents" not in cleaned
    assert "#section-1" not in cleaned
    assert "Section 1: Fixed Deposit Tenures" in cleaned
    assert "₹1,000" in cleaned
    assert "7.50% p.a." in cleaned
    assert "18% GST" in cleaned


def test_extract_document_metadata_parses_effective_date_and_code():
    page1 = (
        "FinBase Personal Loans Master Policy & Operational Manual\n"
        "Document Code: FB-POL-PL-2026-V4\n"
        "Effective Date: October 1, 2026\n"
        "Issuing Authority: FinBase Credit & Underwriting Risk Committee\n"
        "Classification: Official Customer Policy & Knowledge Base\n"
    )
    meta = extract_document_metadata(page1, "sample_5.pdf", "abc123hash", 26)
    assert meta["source_filename"] == "sample_5.pdf"
    assert meta["document_category"] == "Personal Loans"
    assert meta["document_code"] == "FB-POL-PL-2026-V4"
    assert meta["effective_date"] == "October 1, 2026"
    assert meta["page_count"] == 26
    assert meta["document_hash"] == "abc123hash"


def test_canonical_signature_groups_duplicate_numbered_faqs():
    faq_1 = (
        "Q001: What is the minimum balance? (Operational inquiry 1)\n"
        "Under Section 1, zero balance. [Clause SAV-RULE-001].\n"
        "• Verification engine: SAV-AUD-0001."
    )
    faq_42 = (
        "Q042: What is the minimum balance? (Operational inquiry 42)\n"
        "Under Section 1, zero balance. [Clause SAV-RULE-042].\n"
        "• Verification engine: SAV-AUD-0042."
    )
    assert compute_canonical_signature(faq_1) == compute_canonical_signature(faq_42)
    assert extract_policy_reference(faq_1) == "Clause SAV-RULE-001"
