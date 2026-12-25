"""Pydantic response schemas for FinBase RAG API endpoints."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """Citation metadata derived strictly from retrieved knowledge-base chunks."""

    document: str
    document_category: str
    document_code: str = ""
    effective_date: str = ""
    section: str
    page: int = Field(..., ge=1)
    policy_reference: Optional[str] = None
    excerpt: str
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    chunk_id: str


class RetrievalDiagnostics(BaseModel):
    """Operational telemetry for each RAG query."""

    retrieval_latency_ms: float
    total_latency_ms: float
    chunks_considered: int
    chunks_returned: int
    top_relevance_score: float
    rewritten_query: Optional[str] = None
    abstention_reason: Optional[str] = None


class ChatResponse(BaseModel):
    """Structured grounded response from the RAG pipeline."""

    answer: str
    sources: List[SourceCitation] = Field(default_factory=list)
    grounded: bool
    confidence: str = Field(
        default="high",
        description="Grounded confidence level: high, medium, or insufficient.",
    )
    conversation_id: str
    diagnostics: Optional[RetrievalDiagnostics] = None


class ConversationResetResponse(BaseModel):
    """Response after clearing a conversation session."""

    conversation_id: str
    cleared: bool
    message: str


class HealthResponse(BaseModel):
    """Service health and readiness status."""

    status: str
    app_name: str
    version: str
    vector_store_ready: bool
    indexed_documents: int
    indexed_chunks: int
    embedding_model: str
    llm_provider: str
    llm_model: str
    llm_configured: bool


class DocumentSummary(BaseModel):
    """Metadata summary for an indexed FinBase knowledge-base PDF."""

    source_filename: str
    document_category: str
    title: str
    document_code: str
    effective_date: str
    issuing_authority: str
    page_count: int
    chunk_count: int
    document_hash: str
    indexed: bool


class DocumentsResponse(BaseModel):
    """Knowledge-base inventory response."""

    total_documents: int
    total_chunks: int
    documents: List[DocumentSummary]


class IngestResponse(BaseModel):
    """Result of an ingestion run."""

    status: str
    processed_documents: int
    skipped_documents: int
    total_chunks_indexed: int
    details: List[Dict[str, Any]] = Field(default_factory=list)


class EvaluationRunRequest(BaseModel):
    """Optional overrides when running evaluation via API."""

    run_llm_eval: bool = False
    top_k: Optional[int] = Field(default=None, ge=1, le=10)
