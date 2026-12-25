"""Application configuration loaded from environment variables and .env files."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed configuration for the FinBase RAG backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FinBase AI Customer Support Assistant"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Paths
    data_dir: Path = Field(default=BACKEND_ROOT / "data")
    vector_store_dir: Path = Field(default=BACKEND_ROOT / "vector_store")
    chroma_collection_name: str = "finbase_knowledge_base"
    auto_ingest_on_startup: bool = True

    # Embeddings
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 700
    chunk_overlap: int = 100

    # Retrieval
    top_k: int = 6
    retrieval_fetch_k: int = 24
    min_relevance_score: float = 0.52
    enable_hybrid_search: bool = True
    enable_deduplication: bool = True

    # LLM
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3
    llm_retry_base_seconds: float = 1.5
    llm_retry_max_seconds: float = 12.0
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 1024

    # Conversation memory
    max_conversation_turns: int = 6

    # API Security, Proxy Trust & Rate Limiting
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    admin_ingest_token: str = ""
    chat_rate_limit_enabled: bool = True
    chat_rate_limit_requests: int = 20
    chat_rate_limit_window_seconds: int = 60
    trust_proxy_headers: bool = False
    trusted_proxy_cidrs: str = "127.0.0.1/32,::1/128,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10"

    @field_validator("data_dir", "vector_store_dir", mode="before")
    @classmethod
    def _resolve_relative_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (BACKEND_ROOT / path).resolve()
        return path

    @property
    def cors_origin_list(self) -> List[str]:
        """Return sanitized list of allowed CORS origins."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["http://localhost:5173"]

    @property
    def trusted_proxy_cidr_list(self) -> List[str]:
        """Return list of trusted reverse-proxy IPs/CIDRs allowed to supply forwarding headers."""
        return [item.strip() for item in self.trusted_proxy_cidrs.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
