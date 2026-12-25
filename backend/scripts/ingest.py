"""Standalone ingestion CLI to parse, chunk, embed, and persist all 6 FinBase PDFs in ChromaDB."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_pdf_document, verify_required_pdfs
from app.services.embeddings import get_embedding_service
from app.services.preprocessing import compute_sha256
from app.services.vector_store import ChromaVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest")


def run_ingestion(
    settings: Settings | None = None,
    force_reindex: bool = False,
) -> Dict[str, Any]:
    """Execute the full PDF -> chunk -> embedding -> ChromaDB pipeline incrementally."""
    cfg = settings or get_settings()
    start_time = time.perf_counter()

    pdf_paths = verify_required_pdfs(cfg.data_dir)
    vector_store = ChromaVectorStore(
        persist_dir=cfg.vector_store_dir,
        collection_name=cfg.chroma_collection_name,
    )
    embedding_service = None

    processed = 0
    skipped = 0
    details: List[Dict[str, Any]] = []

    for pdf_path in pdf_paths:
        filename = pdf_path.name
        doc_hash = compute_sha256(pdf_path.read_bytes())

        if not force_reindex and vector_store.is_document_current(
            source_filename=filename,
            document_hash=doc_hash,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        ):
            record = vector_store.get_document_record(filename) or {}
            skipped += 1
            details.append(
                {
                    "document": filename,
                    "status": "skipped_unchanged",
                    "chunks": int(record.get("chunk_count", 0)),
                    "document_hash": doc_hash[:12],
                }
            )
            logger.info("Skipping %s (hash %s unchanged).", filename, doc_hash[:12])
            continue

        if embedding_service is None:
            embedding_service = get_embedding_service(cfg.embedding_model_name)

        doc = load_pdf_document(pdf_path)
        chunks = chunk_document(
            doc=doc,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        embeddings = embedding_service.embed_documents([c.text for c in chunks])
        indexed_count = vector_store.upsert_document_chunks(
            doc_metadata=doc.metadata,
            chunks=chunks,
            embeddings=embeddings,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        processed += 1
        details.append(
            {
                "document": filename,
                "status": "indexed",
                "chunks": indexed_count,
                "document_hash": doc_hash[:12],
            }
        )

    elapsed_s = round(time.perf_counter() - start_time, 2)
    total_chunks = vector_store.count()

    return {
        "status": "completed",
        "processed_documents": processed,
        "skipped_documents": skipped,
        "total_chunks_indexed": total_chunks,
        "elapsed_seconds": elapsed_s,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FinBase PDFs into ChromaDB.")
    parser.add_argument("--force", action="store_true", help="Force full re-indexing.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk size.")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Override chunk overlap.")
    args = parser.parse_args()

    cfg = get_settings()
    if args.chunk_size is not None:
        cfg.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        cfg.chunk_overlap = args.chunk_overlap

    summary = run_ingestion(settings=cfg, force_reindex=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
