"""FastAPI endpoint tests covering health, chat, documents, reset, evaluation, and error handling."""

from fastapi.testclient import TestClient
from starlette.requests import Request

from app.config import Settings, get_settings
from app.dependencies import build_service_container, set_container
from app.main import app
from app.security import resolve_client_ip
from app.services.llm_service import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMTimeoutError,
)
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


class StubRateLimitedLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-3.5-flash-lite"

    def is_configured(self) -> bool:
        return True

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMRateLimitError("Rate limited", retry_after_seconds=7)


def _install_stub_llm(stub_llm: BaseLLMProvider, settings_override: Settings | None = None) -> None:
    cfg = settings_override or get_settings()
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

        # Blank conversation_id on reset rejected by Pydantic
        bad_reset = client.post("/api/chat/reset", json={"conversation_id": "   "})
        assert bad_reset.status_code == 422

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


def test_admin_endpoints_enforce_x_admin_token_consistently(monkeypatch):
    with TestClient(app) as client:
        # 1. Disabled (403) when ADMIN_INGEST_TOKEN is empty even in development
        _install_stub_llm(StubHealthyLLM(), Settings(environment="development", admin_ingest_token=""))
        assert client.post("/api/evaluation/run", json={"run_llm_eval": False}).status_code == 403
        assert client.post("/api/ingest", json={"force_reindex": False}).status_code == 403

        # 2. Enforces 401 on missing/wrong token and allows valid token cleanly without leaking token
        secret = "audit-super-secret-admin-token"
        _install_stub_llm(StubHealthyLLM(), Settings(environment="production", admin_ingest_token=secret))

        # Customer chat & GET /api/evaluation still work without admin token
        assert client.post("/api/chat", json={"question": "What is the minimum fixed deposit amount?"}).status_code == 200
        assert client.get("/api/evaluation").status_code == 200

        # Unauthorized attempts
        assert client.post("/api/evaluation/run", json={"run_llm_eval": False}).status_code == 401
        assert client.post("/api/ingest", json={"force_reindex": False}).status_code == 401
        assert client.post(
            "/api/evaluation/run",
            json={"run_llm_eval": False},
            headers={"X-Admin-Token": "wrong-token"},
        ).status_code == 401
        assert client.post(
            "/api/ingest",
            json={"force_reindex": False},
            headers={"X-Admin-Token": "wrong-token"},
        ).status_code == 401

        # Authorized requests succeed cleanly without touching saved report file
        monkeypatch.setattr("app.routes.evaluation.run_evaluation", lambda **_: {"status": "ok", "answer_evaluation_status": "skipped_retrieval_only"})
        monkeypatch.setattr("app.routes.documents.run_ingestion", lambda **_: {"status": "completed", "processed_documents": 0, "skipped_documents": 6, "total_chunks_indexed": 970, "details": []})

        eval_ok = client.post(
            "/api/evaluation/run",
            json={"run_llm_eval": False},
            headers={"X-Admin-Token": secret},
        )
        assert eval_ok.status_code == 200
        assert secret not in eval_ok.text

        ingest_ok = client.post(
            "/api/ingest",
            json={"force_reindex": False},
            headers={"X-Admin-Token": secret},
        )
        assert ingest_ok.status_code == 200
        assert secret not in ingest_ok.text


def test_chat_rate_limiting_and_proxy_header_spoof_resistance():
    with TestClient(app) as client:
        # Upstream 429 propagates cleanly with Retry-After
        _install_stub_llm(StubRateLimitedLLM())
        up_res = client.post("/api/chat", json={"question": "What is the minimum fixed deposit amount?"})
        assert up_res.status_code == 429
        assert up_res.headers.get("Retry-After") == "7"
        assert up_res.json()["error"] == "llm_rate_limited"

        # Per-client API rate limit (2 req / 60s) ignores spoofed X-Forwarded-For when trust_proxy_headers=False
        cfg_rl = Settings(
            chat_rate_limit_enabled=True,
            chat_rate_limit_requests=2,
            chat_rate_limit_window_seconds=60,
            trust_proxy_headers=False,
        )
        _install_stub_llm(StubHealthyLLM(), cfg_rl)

        assert client.post("/api/chat", json={"question": "Minimum FD amount?"}).status_code == 200
        assert client.post(
            "/api/chat",
            json={"question": "Minimum FD amount?"},
            headers={"X-Forwarded-For": "198.51.100.10"},
        ).status_code == 200

        blocked = client.post(
            "/api/chat",
            json={"question": "Minimum FD amount?"},
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1

    # Verify trusted proxy header resolution ignores client-spoofed left-most IP cleanly
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "headers": [(b"x-forwarded-for", b"1.1.1.1, 198.51.100.42, 10.0.0.5")],
        "client": ("10.0.0.2", 50000),
    }
    req = Request(scope)
    assert resolve_client_ip(req, trust_proxy_headers=False) == "10.0.0.2"
    assert resolve_client_ip(req, trust_proxy_headers=True, trusted_proxy_cidrs=["10.0.0.0/8"]) == "198.51.100.42"
