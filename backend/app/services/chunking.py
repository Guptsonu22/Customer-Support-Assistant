"""Section-aware, table-preserving, and FAQ-atomic document chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.document_loader import LoadedDocument
from app.services.preprocessing import (
    compute_canonical_signature,
    extract_policy_reference,
)

_SECTION_HEADING_RE = re.compile(
    r"^(?:Section\s+(?:[A-Z0-9-]+|\d+(?:\.\d+)?)\s*:\s*.+|"
    r"\d+\.\d+\s+[A-Z].+)$"
)
_FAQ_START_RE = re.compile(r"^Q\d{3}:\s+.+")
_TABLE_START_RE = re.compile(r"^\[Structured Table\s*\|")


@dataclass
class DocumentChunk:
    """Self-contained chunk with full citation and retrieval metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, str | int]


@dataclass
class _LogicalUnit:
    """Intermediate logical unit preserving section, page, and content type."""

    page_number: int
    section_title: str
    content_type: str  # "policy_section" | "structured_table" | "faq"
    text: str


def _parse_logical_units(doc: LoadedDocument) -> List[_LogicalUnit]:
    """Group document lines into atomic sections, tables, and FAQ items across pages."""
    units: List[_LogicalUnit] = []

    current_section = str(doc.metadata.get("title", doc.metadata["source_filename"]))
    current_type = "policy_section"
    current_page = 1
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        content = "\n".join(buffer).strip()
        if content:
            units.append(
                _LogicalUnit(
                    page_number=current_page,
                    section_title=current_section,
                    content_type=current_type,
                    text=content,
                )
            )
        buffer = []

    for page in doc.pages:
        lines = page.text.splitlines()
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()

            if not stripped:
                if buffer and buffer[-1] != "":
                    buffer.append("")
                idx += 1
                continue

            if _TABLE_START_RE.match(stripped):
                flush()
                table_lines = [line]
                idx += 1
                while idx < len(lines) and lines[idx].strip().startswith("• "):
                    table_lines.append(lines[idx])
                    idx += 1
                units.append(
                    _LogicalUnit(
                        page_number=page.page_number,
                        section_title=current_section,
                        content_type="structured_table",
                        text="\n".join(table_lines).strip(),
                    )
                )
                continue

            if _SECTION_HEADING_RE.match(stripped):
                # If the buffer only contains a parent heading (e.g. "Section 2: Borrower Eligibility Criteria")
                # followed immediately by a sub-heading ("2.1 Age and Nationality"), keep them together.
                if len(buffer) == 1 and _SECTION_HEADING_RE.match(buffer[0].strip()):
                    current_section = f"{buffer[0].strip()} — {stripped}"
                    current_page = page.page_number
                    buffer.append(stripped)
                    idx += 1
                    continue
                flush()
                current_section = stripped
                current_type = "policy_section"
                current_page = page.page_number
                buffer.append(stripped)
                idx += 1
                continue

            if _FAQ_START_RE.match(stripped):
                flush()
                current_type = "faq"
                current_page = page.page_number
                buffer.append(stripped)
                idx += 1
                continue

            # If buffer currently holds only a heading from the previous page and body starts on a new page,
            # point citation page_number to the page containing the actual body text.
            if (
                (len(buffer) == 1 and _SECTION_HEADING_RE.match(buffer[0].strip()) and page.page_number > current_page)
                or not buffer
            ):
                current_page = page.page_number
            buffer.append(line)
            idx += 1

    flush()
    return units


def _extract_section_intro(unit_text: str, section_title: str, max_chars: int = 220) -> str:
    """Extract concise non-heading intro line(s) preceding a structured table in the same section."""
    lines = []
    for raw in unit_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped == section_title or _SECTION_HEADING_RE.match(stripped):
            continue
        lines.append(stripped)
        if sum(len(x) for x in lines) >= max_chars:
            break
    joined = " ".join(lines).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return joined


def _split_structured_table(
    unit: _LogicalUnit,
    chunk_size: int,
    doc_category: str = "",
    intro_context: str = "",
) -> List[Tuple[str, int, str, str]]:
    """Split oversized tables by rows while preserving banner, product category, and section intro."""
    lines = unit.text.splitlines()
    raw_banner = lines[0]
    row_lines = lines[1:]

    if doc_category and doc_category not in raw_banner:
        banner = raw_banner.replace("[Structured Table |", f"[Structured Table | {doc_category} |", 1)
    else:
        banner = raw_banner

    header_block = f"{banner}\nContext: {intro_context}" if intro_context else banner
    full_text = header_block + ("\n" + "\n".join(row_lines) if row_lines else "")

    if len(full_text) <= chunk_size + 180:
        return [(full_text, unit.page_number, unit.section_title, unit.content_type)]

    pieces: List[Tuple[str, int, str, str]] = []
    current_rows: List[str] = [header_block]
    current_len = len(header_block)

    for row in row_lines:
        if current_len + len(row) + 1 > chunk_size and len(current_rows) > 1:
            pieces.append(("\n".join(current_rows), unit.page_number, unit.section_title, unit.content_type))
            current_rows = [header_block, row]
            current_len = len(header_block) + len(row) + 1
        else:
            current_rows.append(row)
            current_len += len(row) + 1

    if len(current_rows) > 1:
        pieces.append(("\n".join(current_rows), unit.page_number, unit.section_title, unit.content_type))

    return pieces


def chunk_document(
    doc: LoadedDocument,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> List[DocumentChunk]:
    """Chunk a loaded FinBase PDF into section-aware chunks with full metadata."""
    units = _parse_logical_units(doc)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n• ", "\n", ". ", " "],
    )

    doc_title = str(doc.metadata.get("title", ""))
    doc_category = str(doc.metadata["document_category"])
    source_filename = str(doc.metadata["source_filename"])
    document_code = str(doc.metadata.get("document_code", ""))
    effective_date = str(doc.metadata.get("effective_date", ""))
    document_hash = str(doc.metadata["document_hash"])

    raw_chunks: List[Tuple[str, int, str, str]] = []

    for idx_u, unit in enumerate(units):
        if unit.content_type == "structured_table":
            intro_ctx = ""
            if idx_u > 0:
                prev_unit = units[idx_u - 1]
                if prev_unit.content_type == "policy_section" and prev_unit.section_title == unit.section_title:
                    intro_ctx = _extract_section_intro(prev_unit.text, unit.section_title)
            raw_chunks.extend(
                _split_structured_table(
                    unit,
                    chunk_size,
                    doc_category=doc_category,
                    intro_context=intro_ctx,
                )
            )
        elif unit.content_type == "faq":
            # Keep FAQ Q&A atomic whenever within reasonable bound (<= chunk_size + 250)
            if len(unit.text) <= chunk_size + 250:
                enriched = f"[{doc_category} | {unit.section_title}]\n{unit.text}"
                raw_chunks.append((enriched, unit.page_number, unit.section_title, "faq"))
            else:
                for sub in splitter.split_text(unit.text):
                    enriched = f"[{doc_category} | {unit.section_title}]\n{sub}"
                    raw_chunks.append((enriched, unit.page_number, unit.section_title, "faq"))
        else:
            if len(unit.text) <= chunk_size:
                text_out = unit.text
                if unit.section_title and unit.section_title not in text_out:
                    text_out = f"[{doc_category} | {unit.section_title}]\n{text_out}"
                raw_chunks.append((text_out, unit.page_number, unit.section_title, "policy_section"))
            else:
                for sub in splitter.split_text(unit.text):
                    text_out = sub
                    if unit.section_title and not text_out.startswith(unit.section_title):
                        text_out = f"[{doc_category} | {unit.section_title}]\n{text_out}"
                    raw_chunks.append((text_out, unit.page_number, unit.section_title, "policy_section"))

    chunks: List[DocumentChunk] = []
    for idx, (text_out, page_num, section_title, content_type) in enumerate(raw_chunks):
        chunk_id = f"{source_filename}::p{page_num:02d}::c{idx:04d}"
        policy_ref = extract_policy_reference(text_out) or document_code
        canonical_sig = compute_canonical_signature(text_out)

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=text_out,
                metadata={
                    "chunk_id": chunk_id,
                    "source_filename": source_filename,
                    "document_category": doc_category,
                    "document_title": doc_title,
                    "page_number": int(page_num),
                    "section_title": section_title,
                    "policy_reference": policy_ref,
                    "document_code": document_code,
                    "effective_date": effective_date,
                    "document_hash": document_hash,
                    "canonical_signature": canonical_sig,
                    "content_type": content_type,
                    "chunk_index": idx,
                },
            )
        )

    return chunks
