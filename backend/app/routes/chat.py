"""Chat and conversation session management API routes."""

from fastapi import APIRouter, Depends

from app.dependencies import get_container
from app.schemas.chat_schema import ChatRequest, ConversationResetRequest
from app.schemas.response_schema import ChatResponse, ConversationResetResponse
from app.security import enforce_chat_rate_limit

router = APIRouter(prefix="/api", tags=["Chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a grounded financial support question",
    dependencies=[Depends(enforce_chat_rate_limit)],
)
def chat(request: ChatRequest) -> ChatResponse:
    """Run the full RAG pipeline for a customer question and optional conversation session."""
    container = get_container()
    return container.rag_pipeline.answer_question(
        question=request.question,
        conversation_id=request.conversation_id,
        category_filter=request.category_filter,
        top_k=request.top_k,
    )


@router.post(
    "/chat/reset",
    response_model=ConversationResetResponse,
    summary="Clear conversation history for a session",
)
def reset_conversation(request: ConversationResetRequest) -> ConversationResetResponse:
    """Clear stored message turns for a given conversation ID."""
    container = get_container()
    cleared = container.conversation_service.clear_session(request.conversation_id)
    return ConversationResetResponse(
        conversation_id=request.conversation_id,
        cleared=cleared,
        message="Conversation history cleared." if cleared else "Session was already empty.",
    )
