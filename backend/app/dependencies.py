"""Shared application service container and dependency providers."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.services.conversation_service import ConversationService
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.llm_service import BaseLLMProvider, create_llm_provider
from app.services.rag_pipeline import RAGPipeline
from app.services.retriever import KnowledgeRetriever
from app.services.vector_store import ChromaVectorStore

if TYPE_CHECKING:
    from app.security import SlidingWindowRateLimiter


@dataclass
class ServiceContainer:
    """Holds initialized singleton services for the FastAPI application."""

    settings: Settings
    embedding_service: EmbeddingService
    vector_store: ChromaVectorStore
    retriever: KnowledgeRetriever
    conversation_service: ConversationService
    llm_provider: BaseLLMProvider
    rag_pipeline: RAGPipeline
    chat_rate_limiter: "SlidingWindowRateLimiter"


_CONTAINER_LOCK = threading.Lock()
_CONTAINER: ServiceContainer | None = None


def build_service_container(settings: Settings | None = None) -> ServiceContainer:
    """Construct a ServiceContainer from settings (used by app startup and tests)."""
    from app.security import SlidingWindowRateLimiter

    cfg = settings or get_settings()
    embedding_service = get_embedding_service(cfg.embedding_model_name)
    vector_store = ChromaVectorStore(
        persist_dir=cfg.vector_store_dir,
        collection_name=cfg.chroma_collection_name,
    )
    retriever = KnowledgeRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        top_k=cfg.top_k,
        fetch_k=cfg.retrieval_fetch_k,
        min_relevance_score=cfg.min_relevance_score,
        enable_hybrid_search=cfg.enable_hybrid_search,
        enable_deduplication=cfg.enable_deduplication,
    )
    conversation_service = ConversationService(max_turns=cfg.max_conversation_turns)
    llm_provider = create_llm_provider(cfg)
    rag_pipeline = RAGPipeline(
        settings=cfg,
        retriever=retriever,
        llm_provider=llm_provider,
        conversation_service=conversation_service,
    )
    chat_rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.chat_rate_limit_requests,
        window_seconds=cfg.chat_rate_limit_window_seconds,
        enabled=cfg.chat_rate_limit_enabled,
    )
    return ServiceContainer(
        settings=cfg,
        embedding_service=embedding_service,
        vector_store=vector_store,
        retriever=retriever,
        conversation_service=conversation_service,
        llm_provider=llm_provider,
        rag_pipeline=rag_pipeline,
        chat_rate_limiter=chat_rate_limiter,
    )


def get_container() -> ServiceContainer:
    """Return cached singleton ServiceContainer."""
    global _CONTAINER
    with _CONTAINER_LOCK:
        if _CONTAINER is None:
            _CONTAINER = build_service_container()
        return _CONTAINER


def set_container(container: ServiceContainer | None) -> None:
    """Override or reset the cached container (primarily for isolated tests)."""
    global _CONTAINER
    with _CONTAINER_LOCK:
        _CONTAINER = container
