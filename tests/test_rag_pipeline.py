"""Tests for RAGPipeline grounding, abstention, prompt injection hygiene, and follow-ups."""

from typing import List, Tuple

from app.config import get_settings
from app.services.conversation_service import ConversationService
from app.services.embeddings import get_embedding_service
from app.services.llm_service import BaseLLMProvider
from app.services.rag_pipeline import INSUFFICIENT_CONTEXT_ANSWER, RAGPipeline
from app.services.retriever import KnowledgeRetriever
from app.services.vector_store import ChromaVectorStore


class RecordingFakeLLMProvider(BaseLLMProvider):
    """Deterministic stub LLM provider recording system/user prompts for pipeline verification."""

    provider_name = "stub-llm"
    model_name = "stub-model"

    def __init__(self, reply_text: str = "Grounded test answer.") -> None:
        self.reply_text = reply_text
        self.calls: List[Tuple[str, str]] = []

    def is_configured(self) -> bool:
        return True

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply_text


def _build_pipeline(reply_text: str = "Grounded answer.") -> Tuple[RAGPipeline, RecordingFakeLLMProvider]:
    settings = get_settings()
    emb = get_embedding_service(settings.embedding_model_name)
    store = ChromaVectorStore(
        persist_dir=settings.vector_store_dir,
        collection_name=settings.chroma_collection_name,
    )
    retriever = KnowledgeRetriever(
        vector_store=store,
        embedding_service=emb,
        top_k=settings.top_k,
        fetch_k=settings.retrieval_fetch_k,
        min_relevance_score=settings.min_relevance_score,
        enable_hybrid_search=True,
        enable_deduplication=True,
    )
    conv = ConversationService(max_turns=6)
    llm = RecordingFakeLLMProvider(reply_text=reply_text)
    pipeline = RAGPipeline(settings=settings, retriever=retriever, llm_provider=llm, conversation_service=conv)
    return pipeline, llm


def test_rag_pipeline_retrieves_context_and_attaches_verified_citations():
    pipeline, llm = _build_pipeline(
        "The foreclosure charge is 3% of the outstanding principal prior to 24 months plus 18% GST."
    )
    response = pipeline.answer_question("What are personal loan foreclosure charges?")

    assert response.grounded is True
    assert len(llm.calls) == 1
    sys_prompt, user_prompt = llm.calls[0]
    assert "Use only the provided retrieved context" in sys_prompt
    assert "sample_5.pdf" in user_prompt
    assert len(response.sources) >= 1
    assert response.sources[0].document == "sample_5.pdf"


def test_rag_pipeline_abstains_without_calling_llm_on_unsupported_query():
    pipeline, llm = _build_pipeline("Should never be called")
    response = pipeline.answer_question("Does FinBase offer a 30-year home loan?")

    assert response.grounded is False
    assert response.confidence == "insufficient"
    assert response.sources == []
    assert response.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert len(llm.calls) == 0


def test_rag_pipeline_suppresses_citations_if_llm_abstains():
    pipeline, _ = _build_pipeline(INSUFFICIENT_CONTEXT_ANSWER)
    response = pipeline.answer_question("What is the minimum fixed deposit amount?")

    assert response.grounded is False
    assert response.sources == []


def test_rag_pipeline_keeps_citations_when_grounded_answer_adds_partial_caveat():
    partial_reply = (
        "Based on the supplied FinBase knowledge base, the FinBase Neo Credit Card offers:\n"
        "* **Rewards & Cashback:** Flat 1.0% unlimited cashback on eligible retail transactions.\n\n"
        "Information regarding other card tiers is unavailable in the supplied FinBase knowledge base."
    )
    pipeline, _ = _build_pipeline(partial_reply)
    response = pipeline.answer_question("What are the credit card cashback benefits?")

    assert response.grounded is True
    assert len(response.sources) >= 1
    assert response.sources[0].document == "sample_3.pdf"


def test_rag_pipeline_supports_multi_turn_follow_up_rewriting():
    pipeline, llm = _build_pipeline("Senior citizens earn 8.00% p.a. on a 1 to 2-year FD.")
    turn1 = pipeline.answer_question("What is the interest rate on a one-year FD?", conversation_id="conv_test")
    assert turn1.grounded is True

    turn2 = pipeline.answer_question("What about senior citizens?", conversation_id="conv_test")
    assert turn2.grounded is True
    assert turn2.diagnostics is not None
    assert turn2.diagnostics.rewritten_query is not None
    assert "one-year FD" in turn2.diagnostics.rewritten_query
    assert any(src.document == "sample_1.pdf" for src in turn2.sources)
    assert "8.00% p.a." in llm.calls[-1][1]

    # Turn 3 chained follow-up must retain Turn 1 topical FD anchor rather than chaining Turn 2 alone
    turn3 = pipeline.answer_question("What about premature withdrawal?", conversation_id="conv_test")
    assert turn3.grounded is True
    assert turn3.diagnostics is not None
    assert turn3.diagnostics.rewritten_query is not None
    assert "one-year FD" in turn3.diagnostics.rewritten_query
    assert any(src.document == "sample_1.pdf" for src in turn3.sources)

    # Turn 4 switches topic cleanly without inheriting prior FD anchor
    turn4 = pipeline.answer_question("What is the daily UPI transfer limit?", conversation_id="conv_test")
    assert turn4.grounded is True
    assert turn4.diagnostics is not None
    assert turn4.diagnostics.rewritten_query is None
    assert any(src.document == "sample_2.pdf" for src in turn4.sources)


def test_conversation_service_lru_bounds_sessions():
    conv = ConversationService(max_turns=2, max_sessions=2)
    conv.ensure_session("s1")
    conv.add_exchange("s1", "q1", "a1")
    conv.ensure_session("s2")
    conv.add_exchange("s2", "q2", "a2")
    # Touch s1 so s2 becomes least-recently-used before adding s3
    assert len(conv.get_history("s1")) == 2
    conv.ensure_session("s3")
    conv.add_exchange("s3", "q3", "a3")

    assert len(conv.get_history("s1")) == 2
    assert conv.get_history("s2") == []
    assert len(conv.get_history("s3")) == 2
