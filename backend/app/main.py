"""FastAPI entrypoint, lifespan setup, CORS, and structured error handling."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.dependencies import build_service_container, set_container
from app.routes import chat, documents, evaluation, health
from app.services.llm_service import (
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.vector_store import VectorStoreError
from scripts.ingest import run_ingestion

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize services on startup and auto-ingest only if vector store is empty."""
    container = build_service_container(settings)
    set_container(container)

    if container.vector_store.count() == 0 and settings.auto_ingest_on_startup:
        logger.info("Vector store is empty on startup; running initial document ingestion...")
        try:
            summary = run_ingestion(settings=settings, force_reindex=False)
            container.retriever.invalidate_cache()
            logger.info("Initial startup ingestion completed: %s chunks indexed.", summary["total_chunks_indexed"])
        except (OSError, RuntimeError, ValueError, VectorStoreError) as exc:
            logger.error("Startup auto-ingestion failed: %s", exc)
    else:
        logger.info(
            "Vector store ready with %d indexed chunks across %d documents.",
            container.vector_store.count(),
            len(container.vector_store.get_manifest_documents()),
        )
    yield
    set_container(None)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade Retrieval-Augmented Generation (RAG) API for FinBase customer support "
        "grounded strictly in official FinBase financial policy PDFs."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(LLMConfigurationError)
async def _handle_llm_config_error(_: Request, exc: LLMConfigurationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": "llm_not_configured", "detail": str(exc)},
    )


@app.exception_handler(LLMTimeoutError)
async def _handle_llm_timeout(_: Request, exc: LLMTimeoutError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content={"error": "llm_timeout", "detail": str(exc)},
    )


@app.exception_handler(LLMRateLimitError)
async def _handle_llm_rate_limit(_: Request, exc: LLMRateLimitError) -> JSONResponse:
    headers = {"Retry-After": str(exc.retry_after_seconds)} if exc.retry_after_seconds else {}
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"error": "llm_rate_limited", "detail": str(exc)},
        headers=headers,
    )


@app.exception_handler(LLMProviderError)
async def _handle_llm_provider_error(_: Request, exc: LLMProviderError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"error": "llm_provider_error", "detail": str(exc)},
    )


@app.exception_handler(VectorStoreError)
async def _handle_vector_store_error(_: Request, exc: VectorStoreError) -> JSONResponse:
    logger.error("VectorStoreError: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "vector_store_unavailable",
            "detail": "The knowledge-base retrieval service is temporarily unavailable.",
        },
    )


@app.exception_handler(Exception)
async def _handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled backend error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_server_error",
            "detail": "An unexpected internal error occurred. Please try again later.",
        },
    )


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(evaluation.router)
