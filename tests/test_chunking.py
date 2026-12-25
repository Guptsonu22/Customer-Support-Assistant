"""Tests for section-aware, table-preserving, and FAQ-atomic chunking."""

from app.config import get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_pdf_document


def test_chunking_preserves_metadata_faq_and_table_headers():
    settings = get_settings()
    doc = load_pdf_document(settings.data_dir / "sample_1.pdf")
    chunks = chunk_document(doc, chunk_size=700, chunk_overlap=100)

    assert len(chunks) > 50
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))

    required_keys = {
        "chunk_id",
        "source_filename",
        "document_category",
        "page_number",
        "section_title",
        "policy_reference",
        "document_code",
        "effective_date",
        "document_hash",
        "canonical_signature",
    }
    for chunk in chunks:
        assert required_keys.issubset(chunk.metadata.keys())
        assert chunk.metadata["source_filename"] == "sample_1.pdf"
        assert chunk.metadata["document_category"] == "Fixed Deposits & Wealth"
        assert chunk.metadata["effective_date"] == "October 1, 2026"

    # Structured table chunks must keep banner & key-value header bindings
    table_chunks = [c for c in chunks if c.metadata["content_type"] == "structured_table"]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert tc.text.startswith("[Structured Table |")
        assert ":" in tc.text

    # FAQ chunks must contain both question and answer together
    faq_chunks = [c for c in chunks if c.metadata["content_type"] == "faq"]
    assert len(faq_chunks) == 100
    assert "Q001:" in faq_chunks[0].text
    assert "8.00% p.a." in faq_chunks[0].text


def test_chunk_size_configuration_affects_granularity():
    settings = get_settings()
    doc = load_pdf_document(settings.data_dir / "sample_3.pdf")
    small_chunks = chunk_document(doc, chunk_size=400, chunk_overlap=50)
    large_chunks = chunk_document(doc, chunk_size=1000, chunk_overlap=100)
    assert len(small_chunks) > len(large_chunks)
