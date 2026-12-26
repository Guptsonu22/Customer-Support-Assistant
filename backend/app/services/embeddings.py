"""Local embedding service powered by Sentence Transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

import gc
import logging
import threading
from typing import Dict, List

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_EMBEDDING_INSTANCES: Dict[str, "EmbeddingService"] = {}


class EmbeddingService:
    """Thread-safe wrapper around SentenceTransformer loaded lazily once per model name."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._instance_lock = threading.Lock()
        self._model = None

    def _get_model(self):
        if self._model is None:
            with self._instance_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model '%s'...", self.model_name)
                    self._model = SentenceTransformer(self.model_name, device="cpu")
                    gc.collect()
                    logger.info("Embedding model '%s' loaded successfully.", self.model_name)
        return self._model

    def embed_documents(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Generate normalized embedding vectors for a batch of document chunks."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector for a single customer query."""
        model = self._get_model()
        vector = model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0]
        return vector.tolist()


def get_embedding_service(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingService:
    """Return a cached EmbeddingService instance so the model is loaded only once."""
    with _MODEL_LOCK:
        if model_name not in _EMBEDDING_INSTANCES:
            _EMBEDDING_INSTANCES[model_name] = EmbeddingService(model_name=model_name)
        return _EMBEDDING_INSTANCES[model_name]
