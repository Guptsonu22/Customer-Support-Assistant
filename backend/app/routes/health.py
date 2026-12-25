"""Health and readiness check endpoint."""

from fastapi import APIRouter

from app.dependencies import get_container
from app.schemas.response_schema import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check() -> HealthResponse:
    """Return backend, vector store, embedding model, and LLM readiness diagnostics."""
    container = get_container()
    chunk_count = container.vector_store.count()
    manifest_docs = container.vector_store.get_manifest_documents()
    return HealthResponse(
        status="ok" if chunk_count > 0 else "degraded",
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        vector_store_ready=chunk_count > 0,
        indexed_documents=len(manifest_docs),
        indexed_chunks=chunk_count,
        embedding_model=container.settings.embedding_model_name,
        llm_provider=container.llm_provider.provider_name,
        llm_model=container.llm_provider.model_name,
        llm_configured=container.llm_provider.is_configured(),
    )
