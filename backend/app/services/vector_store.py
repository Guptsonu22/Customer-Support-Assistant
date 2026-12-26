"""Persistent ChromaDB vector store with hash tracking and incremental indexing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services.chunking import DocumentChunk

logger = logging.getLogger(__name__)
INDEX_SCHEMA_VERSION = "2"


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB persistence or query operations fail."""


class ChromaVectorStore:
    """Persistent ChromaDB collection wrapper supporting hash-based deduplication."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "finbase_knowledge_base",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.manifest_path = self.persist_dir / "ingestion_manifest.json"

        try:
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # pragma: no cover - defensive DB guard
            raise VectorStoreError(f"Failed to initialize ChromaDB at {self.persist_dir}: {exc}") from exc

    def _load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"documents": {}}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"documents": {}}

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def count(self) -> int:
        """Return total number of indexed chunks in the collection."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count ChromaDB records: {exc}") from exc

    def get_document_record(self, source_filename: str) -> Optional[Dict[str, Any]]:
        """Return recorded manifest entry for source_filename if indexed and present in ChromaDB."""
        manifest = self._load_manifest()
        record = manifest.get("documents", {}).get(source_filename)
        if not record:
            return None
        try:
            existing = self._collection.get(
                where={"source_filename": source_filename},
                limit=1,
                include=[],
            )
            if not existing.get("ids"):
                return None
        except (RuntimeError, ValueError, OSError):
            return None
        return record

    def is_document_current(
        self,
        source_filename: str,
        document_hash: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> bool:
        """Check whether source_filename is already indexed with identical hash and chunking config."""
        record = self.get_document_record(source_filename)
        if not record:
            return False
        return (
            record.get("index_version") == INDEX_SCHEMA_VERSION
            and record.get("document_hash") == document_hash
            and int(record.get("chunk_size", -1)) == chunk_size
            and int(record.get("chunk_overlap", -1)) == chunk_overlap
        )

    def upsert_document_chunks(
        self,
        doc_metadata: Dict[str, Any],
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
        chunk_size: int,
        chunk_overlap: int,
        batch_size: int = 200,
    ) -> int:
        """Replace any prior chunks for a source file and index fresh chunks atomically."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")

        source_filename = str(doc_metadata["source_filename"])
        try:
            # Remove prior chunks for this document to prevent stale chunks on updates
            self._collection.delete(where={"source_filename": source_filename})

            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embs = embeddings[start : start + batch_size]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    documents=[c.text for c in batch_chunks],
                    embeddings=batch_embs,
                    metadatas=[dict(c.metadata) for c in batch_chunks],
                )
        except Exception as exc:
            raise VectorStoreError(f"Failed indexing {source_filename} into ChromaDB: {exc}") from exc

        manifest = self._load_manifest()
        manifest.setdefault("documents", {})[source_filename] = {
            **doc_metadata,
            "index_version": INDEX_SCHEMA_VERSION,
            "chunk_count": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }
        self._save_manifest(manifest)
        logger.info("Indexed %d chunks for %s", len(chunks), source_filename)
        return len(chunks)

    def query_similar(
        self,
        query_embedding: List[float],
        n_results: int = 10,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query ChromaDB for top semantic matches using cosine distance."""
        total = self.count()
        if total == 0:
            return []

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(max(n_results, 1), total),
            "include": ["documents", "metadatas", "distances"],
        }
        if category_filter:
            kwargs["where"] = {"document_category": category_filter}

        try:
            result = self._collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB similarity query failed: {exc}") from exc

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        matches: List[Dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists, strict=False):
            # Cosine distance d in [0, 2]; similarity = max(0, 1 - d)
            semantic_score = max(0.0, min(1.0, 1.0 - float(dist)))
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "semantic_score": semantic_score,
                }
            )
        return matches

    def get_all_chunks(
        self,
        category_filter: Optional[str] = None,
        include_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """Fetch all stored chunks and metadata (used for hybrid lexical and exact fallback scoring)."""
        total = self.count()
        if total == 0:
            return []
        try:
            include_fields = ["documents", "metadatas", "embeddings"] if include_embeddings else ["documents", "metadatas"]
            kwargs: Dict[str, Any] = {"include": include_fields}
            if category_filter:
                kwargs["where"] = {"document_category": category_filter}
            data = self._collection.get(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"Failed fetching chunks from ChromaDB: {exc}") from exc

        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        embs = data.get("embeddings") if include_embeddings else None
        if embs is None:
            embs = [None] * len(ids)

        items: List[Dict[str, Any]] = []
        for cid, doc, meta, emb in zip(ids, docs, metas, embs, strict=False):
            entry: Dict[str, Any] = {"chunk_id": cid, "text": doc, "metadata": meta or {}}
            if emb is not None:
                entry["embedding"] = emb
            items.append(entry)
        return items

    def get_manifest_documents(self) -> Dict[str, Any]:
        """Return manifest records reconciled with live ChromaDB chunk counts."""
        manifest = self._load_manifest().get("documents", {})
        if self.count() == 0:
            return {}
        return manifest
