"""FastAPI endpoint tests covering health, chat, documents, reset, evaluation, and error handling."""

from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import build_service_container, set_container
from app.main import app
from app.services.llm_service import BaseLLMProvider, LLMConfigurationError, LLMTimeoutError
from app.services.rag_pipeline import RAGPipeline


class StubHealthyLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return True

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        return "FinBase digital Fixed Deposits require a minimum deposit of ₹1,000 up to ₹50,00,000 per booking."


class StubTimeoutLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return True

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMTimeoutError("The AI assistant timed out while generating a response.")


class StubUnconfiguredLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return False

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMConfigurationError("GEMINI_API_KEY is not configured.")


def _install_stub_llm(stub_llm: BaseLLMProvider) -> None:
    cfg = get_settings()
    container = build_service_container(cfg)
    container.llm_provider = stub_llm
    container.rag_pipeline = RAGPipeline(
        settings=cfg,
        retriever=container.retriever,
        llm_provider=stub_llm,
        conversation_service=container.conversation_service,
    )
    set_container(container)


def test_health_and_documents_endpoints():
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["vector_store_ready"] is True
        assert health_data["indexed_documents"] == 6
        assert health_data["indexed_chunks"] > 0

        docs_res = client.get("/api/documents")
        assert docs_res.status_code == 200
        docs_data = docs_res.json()
        assert docs_data["total_documents"] == 6
        assert len(docs_data["documents"]) == 6
        assert all(d["indexed"] for d in docs_data["documents"])


def test_chat_and_reset_endpoints_success():
    with TestClient(app) as client:
        _install_stub_llm(StubHealthyLLM())
        res = client.post(
            "/api/chat",
            json={"question": "What is the minimum fixed deposit amount?", "conversation_id": "api_sess_1"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["grounded"] is True
        assert "₹1,000" in data["answer"]
        assert data["conversation_id"] == "api_sess_1"
        assert len(data["sources"]) >= 1
        assert data["sources"][0]["document"] == "sample_1.pdf"

        reset_res = client.post("/api/chat/reset", json={"conversation_id": "api_sess_1"})
        assert reset_res.status_code == 200
        assert reset_res.json()["cleared"] is True


def test_chat_validation_and_error_handling():
    with TestClient(app) as client:
        # Blank question rejected by Pydantic
        bad_res = client.post("/api/chat", json={"question": "   "})
        assert bad_res.status_code == 422

        # Missing API key returns structured 503 without exposing secrets
        _install_stub_llm(StubUnconfiguredLLM())
        unconf_res = client.post("/api/chat", json={"question": "What is the minimum fixed deposit amount?"})
        assert unconf_res.status_code == 503
        assert unconf_res.json()["error"] == "llm_not_configured"

        # Timeout returns 504
        _install_stub_llm(StubTimeoutLLM())
        timeout_res = client.post("/api/chat", json={"question": "What is the minimum fixed deposit amount?"})
        assert timeout_res.status_code == 504
        assert timeout_res.json()["error"] == "llm_timeout"


def test_evaluation_endpoint_returns_saved_report():
    with TestClient(app) as client:
        eval_res = client.get("/api/evaluation")
        assert eval_res.status_code == 200
        data = eval_res.json()
        assert "retrieval_evaluation" in data
        assert "operational_metrics" in data
