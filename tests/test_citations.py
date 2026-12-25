"""Tests for verified citation mapping and weak-tail noise suppression."""

from app.services.citation_service import build_citations
from app.services.retriever import RetrievedChunk


def test_build_citations_maps_exact_chunk_metadata_and_filters_weak_tail():
    chunks = [
        RetrievedChunk(
            chunk_id="sample_5.pdf::p03::c0010",
            text="[Personal Loans | Section 6.2]\nForeclosure charge is 3% prior to 24 months.",
            metadata={
                "source_filename": "sample_5.pdf",
                "document_category": "Personal Loans",
                "document_code": "FB-POL-PL-2026-V4",
                "effective_date": "October 1, 2026",
                "section_title": "Section 6.2: Foreclosure Charges & Rules",
                "page_number": 3,
                "policy_reference": "Section 6.2",
            },
            semantic_score=0.80,
            lexical_score=0.70,
            relevance_score=0.78,
        ),
        RetrievedChunk(
            chunk_id="sample_1.pdf::p08::c0040",
            text="Unrelated low scoring fallback chunk.",
            metadata={
                "source_filename": "sample_1.pdf",
                "document_category": "Fixed Deposits & Wealth",
                "document_code": "FB-POL-FDW-2026-V3",
                "effective_date": "October 1, 2026",
                "section_title": "Section 22",
                "page_number": 8,
                "policy_reference": "Section 22",
            },
            semantic_score=0.22,
            lexical_score=0.10,
            relevance_score=0.20,
        ),
    ]

    citations = build_citations(chunks, min_relevance_score=0.50, max_citations=4)
    assert len(citations) == 1
    assert citations[0].document == "sample_5.pdf"
    assert citations[0].page == 3
    assert citations[0].section == "Section 6.2: Foreclosure Charges & Rules"
    assert citations[0].policy_reference == "Section 6.2"
    assert "3% prior to 24 months" in citations[0].excerpt
