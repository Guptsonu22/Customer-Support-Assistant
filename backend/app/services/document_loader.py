"""PDF document loader preserving page numbers, font-aware currency symbols, and tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf

from app.services.preprocessing import (
    clean_page_text,
    compute_sha256,
    extract_document_metadata,
)
from app.services.table_extractor import (
    ExtractedTable,
    extract_tables_from_page,
    format_table_rows,
)

logger = logging.getLogger(__name__)

REQUIRED_PDF_FILENAMES: Tuple[str, ...] = (
    "sample_1.pdf",
    "sample_2.pdf",
    "sample_3.pdf",
    "sample_4.pdf",
    "sample_5.pdf",
    "sample_6.pdf",
)


@dataclass
class PageContent:
    """Extracted content for a single PDF page."""

    page_number: int
    text: str
    tables: List[ExtractedTable] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class LoadedDocument:
    """Full parsed PDF document with validated metadata and page contents."""

    source_path: Path
    metadata: Dict[str, str | int]
    pages: List[PageContent]


def _point_in_any_bbox(
    x: float,
    y: float,
    bboxes: List[Tuple[float, float, float, float]],
    margin: float = 2.0,
) -> bool:
    for x0, y0, x1, y1 in bboxes:
        if (x0 - margin) <= x <= (x1 + margin) and (y0 - margin) <= y <= (y1 + margin):
            return True
    return False


def _extract_non_table_lines(
    page: pymupdf.Page,
    table_bboxes: List[Tuple[float, float, float, float]],
) -> List[Tuple[float, str]]:
    """Extract text lines outside table bounding boxes with ZapfDingbats currency repair."""
    page_dict = page.get_text("dict")
    lines_with_y: List[Tuple[float, str]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            x0, y0, x1, y1 = line["bbox"]
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            if _point_in_any_bbox(cx, cy, table_bboxes):
                continue

            parts: List[str] = []
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                font_name = span.get("font", "")
                if "Zapf" in font_name and span_text.strip() in {"I", "n"}:
                    parts.append("₹")
                else:
                    parts.append(span_text)
            line_text = "".join(parts).rstrip()
            if line_text.strip():
                lines_with_y.append((y0, line_text))

    return lines_with_y


def _all_table_bboxes(page: pymupdf.Page) -> List[Tuple[float, float, float, float]]:
    """Collect all table bounding boxes on a page, including header-only split fragments."""
    finder = page.find_tables()
    if not finder or not finder.tables:
        return []
    return [tuple(t.bbox) for t in finder.tables]


def verify_required_pdfs(data_dir: Path) -> List[Path]:
    """Verify all six FinBase source PDFs exist in data_dir and return sorted paths."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    missing = [name for name in REQUIRED_PDF_FILENAMES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required FinBase knowledge-base PDFs in {data_dir}: {', '.join(missing)}"
        )

    return [data_dir / name for name in REQUIRED_PDF_FILENAMES]


def load_pdf_document(pdf_path: Path) -> LoadedDocument:
    """Load a single PDF, preserving page boundaries, tables, and document metadata."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    file_bytes = pdf_path.read_bytes()
    doc_hash = compute_sha256(file_bytes)

    pages: List[PageContent] = []
    active_headers: Optional[List[str]] = None
    last_section_heading = ""
    page1_raw_text = ""

    with pymupdf.open(str(pdf_path)) as doc:
        page_count = len(doc)
        for page_index, page in enumerate(doc):
            page_num = page_index + 1
            raw_text = page.get_text("text")
            if page_num == 1:
                page1_raw_text = raw_text

            table_bboxes = _all_table_bboxes(page)
            extracted_tables, active_headers = extract_tables_from_page(
                page=page,
                pdf_path=str(pdf_path),
                page_number=page_num,
                active_headers=active_headers,
            )
            for tab in extracted_tables:
                if tab.bbox not in table_bboxes:
                    table_bboxes.append(tab.bbox)

            text_lines = _extract_non_table_lines(page, table_bboxes)

            # Merge non-table text lines and structured tables by vertical reading order
            items: List[Tuple[float, int, str, object]] = []
            for y0, line_text in text_lines:
                items.append((y0, 0, "text", line_text))
            for tab in extracted_tables:
                items.append((tab.bbox[1], 1, "table", tab))
            items.sort(key=lambda item: (round(item[0], 1), item[1]))

            merged_parts: List[str] = []
            for _, _, kind, payload in items:
                if kind == "text":
                    line_str = str(payload)
                    stripped = line_str.strip()
                    if stripped.startswith("Section ") or (
                        len(stripped) < 100 and stripped[:3] in {"1.1", "1.2", "1.3", "2.1", "2.2", "2.3", "3.1", "3.2", "3.3", "4.1", "4.2", "5.1", "5.2"}
                    ):
                        last_section_heading = stripped
                    merged_parts.append(line_str)
                else:
                    tab_obj = payload
                    assert isinstance(tab_obj, ExtractedTable)
                    formatted = format_table_rows(
                        headers=tab_obj.headers,
                        rows=tab_obj.rows,
                        section_title=last_section_heading,
                        page_number=page_num,
                    )
                    tab_obj.formatted_text = formatted
                    merged_parts.append("\n" + formatted + "\n")

            cleaned = clean_page_text("\n".join(merged_parts))
            pages.append(
                PageContent(
                    page_number=page_num,
                    text=cleaned,
                    tables=extracted_tables,
                    raw_text=raw_text,
                )
            )

    metadata = extract_document_metadata(
        page1_raw_text=page1_raw_text,
        source_filename=pdf_path.name,
        document_hash=doc_hash,
        page_count=page_count,
    )
    logger.info(
        "Loaded %s (%d pages, code=%s, effective=%s)",
        pdf_path.name,
        page_count,
        metadata.get("document_code"),
        metadata.get("effective_date"),
    )
    return LoadedDocument(source_path=pdf_path, metadata=metadata, pages=pages)


def load_all_documents(data_dir: Path) -> List[LoadedDocument]:
    """Verify and load all six required FinBase knowledge-base PDFs."""
    pdf_paths = verify_required_pdfs(data_dir)
    return [load_pdf_document(path) for path in pdf_paths]
