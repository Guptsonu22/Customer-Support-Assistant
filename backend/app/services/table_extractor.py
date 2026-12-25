"""Financial table extraction with PyMuPDF primary extraction and pdfplumber fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pymupdf

from app.services.preprocessing import normalize_financial_symbols

logger = logging.getLogger(__name__)

# Patterns indicating a row is a data row rather than a column header row
_DATA_ROW_CODE_RE = re.compile(
    r"^(?:PAY-ERR-\d+|CC-SEC-\d+|SAV-OPS-\d+|MET-PL-\d+|PL-[A-Z]+|"
    r"Large Cap|Overnight|24K|Fixed Deposit|Data at Rest|Data in Transit|"
    r"Mobile App|Database Access|UPI & IMPS|NEFT & RTGS|Account Closure|"
    r"P2P|P2M|ATM|IMPS|POS|Recurring)",
    re.IGNORECASE,
)


@dataclass
class ExtractedTable:
    """Structured representation of a PDF table anchored to its bounding box and section."""

    page_number: int
    bbox: Tuple[float, float, float, float]
    headers: List[str]
    rows: List[List[str]]
    formatted_text: str


def _clean_cell(cell: Optional[str]) -> str:
    if not cell:
        return ""
    text = normalize_financial_symbols(str(cell))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _looks_like_data_row(row: Sequence[str], active_headers: Optional[List[str]]) -> bool:
    if not row:
        return False
    first = row[0].strip()
    if active_headers and len(row) == len(active_headers):
        if _DATA_ROW_CODE_RE.match(first):
            return True
        if any(ch in cell for cell in row for ch in ("₹", "%", "+")):
            return True
    return False


def format_table_rows(
    headers: List[str],
    rows: List[List[str]],
    section_title: str = "",
    page_number: int = 1,
) -> str:
    """Convert table rows into header-bound records so financial columns stay linked to values."""
    if not rows:
        return ""

    context_parts = []
    if section_title:
        context_parts.append(section_title)
    context_parts.append(f"Page {page_number}")
    header_banner = f"[Structured Table | {' | '.join(context_parts)}]"

    formatted_lines = [header_banner]
    effective_headers = headers if headers else [f"Column {idx + 1}" for idx in range(len(rows[0]))]

    for row in rows:
        pairs = []
        for col_idx, value in enumerate(row):
            col_name = (
                effective_headers[col_idx]
                if col_idx < len(effective_headers) and effective_headers[col_idx]
                else f"Column {col_idx + 1}"
            )
            if value:
                pairs.append(f"{col_name}: {value}")
        if pairs:
            formatted_lines.append("• " + " | ".join(pairs))

    return "\n".join(formatted_lines)


def _extract_with_pdfplumber(
    pdf_path: str,
    page_number: int,
    plumber_doc: Optional[object] = None,
) -> List[Tuple[Tuple[float, float, float, float], List[List[str]]]]:
    """Fallback table extraction using pdfplumber when PyMuPDF fails or produces collapsed cells."""
    try:
        import pdfplumber  # Lazy import so module stays lightweight unless needed
    except ImportError:
        logger.warning("pdfplumber not installed; skipping fallback table extraction.")
        return []

    results: List[Tuple[Tuple[float, float, float, float], List[List[str]]]] = []
    if plumber_doc is not None:
        pages = getattr(plumber_doc, "pages", [])
        if page_number - 1 < len(pages):
            page = pages[page_number - 1]
            for table in page.find_tables():
                raw_rows = table.extract() or []
                cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows if any(_clean_cell(c) for c in row)]
                if cleaned_rows:
                    results.append((tuple(table.bbox), cleaned_rows))
        return results

    with pdfplumber.open(pdf_path) as doc:
        if page_number - 1 >= len(doc.pages):
            return results
        page = doc.pages[page_number - 1]
        for table in page.find_tables():
            raw_rows = table.extract() or []
            cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows if any(_clean_cell(c) for c in row)]
            if cleaned_rows:
                results.append((tuple(table.bbox), cleaned_rows))
    return results


def _has_malformed_table(raw_tables: List[Tuple[Tuple[float, float, float, float], List[List[str]]]]) -> bool:
    """Detect whether PyMuPDF table extraction collapsed columns or dropped content."""
    for _, rows in raw_tables:
        if not rows:
            return True
        if len(rows[0]) == 1 and len(rows) > 1:
            return True
    return False


def extract_tables_from_page(
    page: pymupdf.Page,
    pdf_path: str,
    page_number: int,
    active_headers: Optional[List[str]] = None,
    plumber_doc: Optional[object] = None,
) -> Tuple[List[ExtractedTable], Optional[List[str]]]:
    """Extract tables from a PDF page, handling cross-page header continuation and pdfplumber fallback."""
    raw_tables: List[Tuple[Tuple[float, float, float, float], List[List[str]]]] = []
    pymupdf_failed = False

    try:
        finder = page.find_tables()
        if finder and finder.tables:
            for table in finder.tables:
                extracted = table.extract() or []
                cleaned_rows = [[_clean_cell(c) for c in row] for row in extracted if any(_clean_cell(c) for c in row)]
                if cleaned_rows:
                    raw_tables.append((tuple(table.bbox), cleaned_rows))
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.warning("PyMuPDF find_tables failed on %s p.%d: %s", pdf_path, page_number, exc)
        pymupdf_failed = True

    # Trigger pdfplumber fallback only if PyMuPDF failed, produced malformed tables,
    # or the page contains drawn grid rectangles without PyMuPDF detecting a table.
    has_grid_drawings = (not raw_tables) and len(page.get_drawings()) >= 8
    if pymupdf_failed or _has_malformed_table(raw_tables) or has_grid_drawings:
        plumber_tables = _extract_with_pdfplumber(pdf_path, page_number, plumber_doc=plumber_doc)
        if plumber_tables and (not raw_tables or len(plumber_tables) >= len(raw_tables)):
            raw_tables = plumber_tables

    extracted_tables: List[ExtractedTable] = []
    current_headers = active_headers

    for bbox, rows in raw_tables:
        if not rows:
            continue

        first_row = rows[0]
        if current_headers and _looks_like_data_row(first_row, current_headers):
            headers = list(current_headers)
            data_rows = rows
        else:
            headers = first_row
            data_rows = rows[1:]
            current_headers = headers

        if not data_rows:
            # Header-only fragment at very bottom of page (e.g., split right after header)
            continue

        formatted = format_table_rows(headers=headers, rows=data_rows, page_number=page_number)
        extracted_tables.append(
            ExtractedTable(
                page_number=page_number,
                bbox=bbox,
                headers=headers,
                rows=data_rows,
                formatted_text=formatted,
            )
        )

    return extracted_tables, current_headers
