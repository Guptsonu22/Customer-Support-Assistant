"""Inspect extracted PDF metadata, tables, currency symbols, and section-aware chunks."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.services.chunking import chunk_document
from app.services.document_loader import load_all_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect FinBase PDF loading and chunking.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk size.")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Override chunk overlap.")
    parser.add_argument("--samples", type=int, default=1, help="Number of sample chunks to preview per doc.")
    args = parser.parse_args()

    settings = get_settings()
    chunk_size = args.chunk_size or settings.chunk_size
    chunk_overlap = args.chunk_overlap or settings.chunk_overlap

    docs = load_all_documents(settings.data_dir)
    total_chunks = 0
    total_unique = 0

    for doc in docs:
        chunks = chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total_chunks += len(chunks)
        unique_sigs = len({c.metadata["canonical_signature"] for c in chunks})
        total_unique += unique_sigs
        type_counts = dict(Counter(c.metadata["content_type"] for c in chunks))
        rupee_count = sum(c.text.count("₹") for c in chunks)

        print("=" * 80)
        print(
            f"{doc.metadata['source_filename']} | {doc.metadata['document_category']} | "
            f"code={doc.metadata['document_code']} | effective={doc.metadata['effective_date']} | "
            f"pages={doc.metadata['page_count']}"
        )
        print(
            f"  chunks={len(chunks)} | unique_canonical_sigs={unique_sigs} | "
            f"types={type_counts} | ₹_symbols={rupee_count}"
        )

        printed = 0
        for chunk in chunks:
            if chunk.metadata["content_type"] in {"policy_section", "structured_table"} and printed < args.samples + 2:
                if chunk.metadata["chunk_index"] == 0:
                    continue
                print(f"  -- [{chunk.chunk_id}] ({chunk.metadata['content_type']}) --")
                print("  " + chunk.text[:320].replace("\n", "\n  "))
                printed += 1

    print("=" * 80)
    print(f"TOTAL: documents={len(docs)}, chunks={total_chunks}, unique_signatures={total_unique}")


if __name__ == "__main__":
    main()
