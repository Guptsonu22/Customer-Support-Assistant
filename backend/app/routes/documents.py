"""Knowledge-base inventory and protected ingestion API routes."""

import hmac
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, status

from app.dependencies import get_container
from app.schemas.chat_schema import IngestRequest
from app.schemas.response_schema import DocumentSummary, DocumentsResponse, IngestResponse
from app.services.document_loader import REQUIRED_PDF_FILENAMES
from app.services.preprocessing import DOCUMENT_CATEGORY_MAP
from scripts.ingest import run_ingestion

router = APIRouter(prefix="/api", tags=["Documents"])


@router.get("/documents", response_model=DocumentsResponse, summary="List indexed FinBase knowledge-base documents")
def list_documents() -> DocumentsResponse:
    """Return metadata and chunk counts for all six FinBase policy PDFs."""
    container = get_container()
    manifest_docs = container.vector_store.get_manifest_documents()
    total_chunks = container.vector_store.count()

    summaries = []
    for filename in REQUIRED_PDF_FILENAMES:
        record = manifest_docs.get(filename)
        if record:
            summaries.append(
                DocumentSummary(
                    source_filename=filename,
                    document_category=str(record.get("document_category", DOCUMENT_CATEGORY_MAP.get(filename, ""))),
                    title=str(record.get("title", filename)),
                    document_code=str(record.get("document_code", "")),
                    effective_date=str(record.get("effective_date", "")),
                    issuing_authority=str(record.get("issuing_authority", "")),
                    page_count=int(record.get("page_count", 0)),
                    chunk_count=int(record.get("chunk_count", 0)),
                    document_hash=str(record.get("document_hash", "")),
                    indexed=True,
                )
            )
        else:
            summaries.append(
                DocumentSummary(
                    source_filename=filename,
                    document_category=DOCUMENT_CATEGORY_MAP.get(filename, ""),
                    title=filename,
                    document_code="",
                    effective_date="",
                    issuing_authority="",
                    page_count=0,
                    chunk_count=0,
                    document_hash="",
                    indexed=False,
                )
            )

    return DocumentsResponse(
        total_documents=sum(1 for doc in summaries if doc.indexed),
        total_chunks=total_chunks,
        documents=summaries,
    )


@router.post("/ingest", response_model=IngestResponse, summary="Trigger incremental or forced document ingestion")
def trigger_ingestion(
    request: Optional[IngestRequest] = None,
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> IngestResponse:
    """Administrative endpoint to re-index FinBase knowledge-base PDFs into ChromaDB."""
    container = get_container()
    cfg = container.settings

    expected_token = cfg.admin_ingest_token.strip()
    if cfg.environment.lower() != "development" and not expected_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrative ingestion requires ADMIN_INGEST_TOKEN in non-development environments.",
        )
    if expected_token:
        provided = (x_admin_token or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-Admin-Token header.",
            )

    force_reindex = request.force_reindex if request else False
    summary = run_ingestion(settings=cfg, force_reindex=force_reindex)
    container.retriever.invalidate_cache()

    return IngestResponse(
        status=summary["status"],
        processed_documents=summary["processed_documents"],
        skipped_documents=summary["skipped_documents"],
        total_chunks_indexed=summary["total_chunks_indexed"],
        details=summary["details"],
    )
