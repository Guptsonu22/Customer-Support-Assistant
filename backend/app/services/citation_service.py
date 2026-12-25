"""Source citation construction strictly from verified retrieved vector-store chunks."""

from __future__ import annotations

import re
from typing import List

from app.schemas.response_schema import SourceCitation
from app.services.retriever import RetrievedChunk


def _build_clean_excerpt(text: str, max_chars: int = 320) -> str:
    """Create a readable excerpt without stripping critical leading context."""
    # Remove internal enrichment prefix like '[Personal Loans | Section 6.2...]\n'
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    truncated = cleaned[:max_chars].rsplit(" ", 1)[0]
    return truncated.rstrip(".,;:") + "..."


def build_citations(
    chunks: List[RetrievedChunk],
    min_relevance_score: float = 0.35,
    max_citations: int = 4,
) -> List[SourceCitation]:
    """Map retrieved chunks into verified SourceCitation objects, filtering weak tail noise."""
    if not chunks:
        return []

    top_score = chunks[0].relevance_score
    cutoff = max(min_relevance_score * 0.80, top_score - 0.25)

    citations: List[SourceCitation] = []
    seen_keys = set()

    for chunk in chunks:
        if chunk.relevance_score < cutoff and len(citations) >= 1:
            continue

        meta = chunk.metadata
        source_filename = str(meta.get("source_filename", "unknown.pdf"))
        page_num = int(meta.get("page_number", 1))
        section_title = str(meta.get("section_title", "Policy Section"))
        dedup_key = (source_filename, page_num, section_title)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        policy_ref = meta.get("policy_reference")
        citations.append(
            SourceCitation(
                document=source_filename,
                document_category=str(meta.get("document_category", "")),
                document_code=str(meta.get("document_code", "")),
                effective_date=str(meta.get("effective_date", "")),
                section=section_title,
                page=page_num,
                policy_reference=str(policy_ref) if policy_ref else None,
                excerpt=_build_clean_excerpt(chunk.text),
                relevance_score=round(float(chunk.relevance_score), 4),
                chunk_id=chunk.chunk_id,
            )
        )
        if len(citations) >= max_citations:
            break

    return citations
