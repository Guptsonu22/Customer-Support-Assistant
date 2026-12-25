"""Tests for PDF verification, text extraction, rupee preservation, and cross-page tables."""

from pathlib import Path

import pytest

from app.config import get_settings
from app.services.document_loader import (
    REQUIRED_PDF_FILENAMES,
    load_all_documents,
    verify_required_pdfs,
)


def test_all_six_pdfs_exist_and_verify():
    settings = get_settings()
    paths = verify_required_pdfs(settings.data_dir)
    assert [p.name for p in paths] == list(REQUIRED_PDF_FILENAMES)


def test_missing_pdf_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        verify_required_pdfs(tmp_path)


def test_loaded_documents_preserve_metadata_currency_and_cross_page_tables():
    settings = get_settings()
    docs = load_all_documents(settings.data_dir)
    assert len(docs) == 6

    expected_codes = {
        "sample_1.pdf": ("Fixed Deposits & Wealth", "FB-POL-FDW-2026-V3"),
        "sample_2.pdf": ("UPI & Payments", "FB-SOP-PAY-2026-V4"),
        "sample_3.pdf": ("Credit Cards", "FB-POL-CC-2026-V5"),
        "sample_4.pdf": ("Savings Accounts", "FB-POL-SAV-2026-V3"),
        "sample_5.pdf": ("Personal Loans", "FB-POL-PL-2026-V4"),
        "sample_6.pdf": ("KYC & Security", "FB-POL-KYC-SEC-2026-V5"),
    }

    for doc in docs:
        fname = str(doc.metadata["source_filename"])
        category, code = expected_codes[fname]
        assert doc.metadata["document_category"] == category
        assert doc.metadata["document_code"] == code
        assert doc.metadata["effective_date"] == "October 1, 2026"
        full_text = "\n".join(p.text for p in doc.pages)
        assert "₹" in full_text
        # Verify ZapfDingbats 'I' artifact before digits was completely eliminated
        assert "I1,000" not in full_text
        assert "I1,00,000" not in full_text

    docs_by_name = {str(d.metadata["source_filename"]): d for d in docs}

    # Verify cross-page table continuation on sample_2.pdf page 3 preserves headers
    sample_2 = docs_by_name["sample_2.pdf"]
    p3_text = sample_2.pages[2].text
    assert "Protocol ID: PAY-ERR-504" in p3_text
    assert "Response Code: U88" in p3_text

    # Verify cross-page table continuation on sample_4.pdf page 9 preserves headers
    sample_4 = docs_by_name["sample_4.pdf"]
    p9_text = sample_4.pages[8].text
    assert "Banking Service: Account Closure Fee (within 14 days)" in p9_text
    assert "Standard Charge: ₹0 (Free)" in p9_text
