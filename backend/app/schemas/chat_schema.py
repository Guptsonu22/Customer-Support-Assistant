"""Pydantic request schemas for chat, session management, and ingestion."""

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Customer support chat request payload."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer question regarding FinBase products or policies.",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional session ID for multi-turn conversation follow-ups.",
    )
    category_filter: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional document category filter (leave empty for cross-product queries).",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for number of retrieved knowledge chunks.",
    )

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned


class ConversationResetRequest(BaseModel):
    """Request to reset or clear a conversation session."""

    conversation_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("conversation_id")
    @classmethod
    def _strip_conversation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation ID cannot be blank.")
        return cleaned


class IngestRequest(BaseModel):
    """Administrative ingestion request options."""

    force_reindex: bool = Field(
        default=False,
        description="Force re-chunking and re-indexing even if document hashes are unchanged.",
    )
