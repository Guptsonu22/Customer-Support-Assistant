"""Tests for GeminiLLMProvider SDK initialization, model configuration, timeout, and errors."""

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.config import Settings
from app.services.llm_service import (
    GeminiLLMProvider,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    create_llm_provider,
)


def test_create_llm_provider_respects_configuration():
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-placeholder-only",
        gemini_model="gemini-2.5-pro",
        llm_timeout_seconds=15.0,
        llm_temperature=0.05,
        llm_max_output_tokens=512,
    )
    provider = create_llm_provider(settings)
    assert isinstance(provider, GeminiLLMProvider)
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini-2.5-pro"
    assert provider.is_configured() is True

    bad_settings = Settings(llm_provider="unknown-provider")
    with pytest.raises(LLMConfigurationError):
        create_llm_provider(bad_settings)


def test_gemini_provider_missing_key_raises_configuration_error():
    provider = GeminiLLMProvider(api_key="")
    assert provider.is_configured() is False
    with pytest.raises(LLMConfigurationError):
        provider.generate_grounded_answer("system", "question")


def test_gemini_provider_initializes_sdk_client_and_handles_responses(monkeypatch):
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(text="Minimum FD deposit is ₹1,000.")

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["timeout_ms"] = http_options.timeout
            self.models = FakeModels()

    monkeypatch.setattr("app.services.llm_service.genai.Client", FakeClient)

    provider = GeminiLLMProvider(
        api_key="dummy-key-value",
        model_name="gemini-3.5-flash-lite",
        timeout_seconds=12.5,
        temperature=0.1,
        max_output_tokens=768,
    )
    out = provider.generate_grounded_answer("Strict system prompt", "User prompt")

    assert out == "Minimum FD deposit is ₹1,000."
    assert captured["api_key"] == "dummy-key-value"
    assert captured["timeout_ms"] == 12500
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert captured["contents"] == "User prompt"
    assert captured["config"].system_instruction == "Strict system prompt"
    assert captured["config"].temperature == 0.1
    assert captured["config"].max_output_tokens == 768


def test_gemini_provider_handles_timeout_auth_and_empty_errors(monkeypatch):
    class TimeoutModels:
        def generate_content(self, **_):
            raise TimeoutError("deadline exceeded")

    class TimeoutClient:
        def __init__(self, **_):
            self.models = TimeoutModels()

    monkeypatch.setattr("app.services.llm_service.genai.Client", TimeoutClient)
    p_timeout = GeminiLLMProvider(api_key="dummy")
    with pytest.raises(LLMTimeoutError):
        p_timeout.generate_grounded_answer("sys", "usr")

    class GatewayTimeoutModels:
        def generate_content(self, **_):
            raise genai_errors.APIError(504, {"error": {"message": "Deadline exceeded"}})

    class GatewayTimeoutClient:
        def __init__(self, **_):
            self.models = GatewayTimeoutModels()

    monkeypatch.setattr("app.services.llm_service.genai.Client", GatewayTimeoutClient)
    p_504 = GeminiLLMProvider(api_key="dummy")
    with pytest.raises(LLMTimeoutError):
        p_504.generate_grounded_answer("sys", "usr")

    class AuthErrorModels:
        def generate_content(self, **_):
            raise genai_errors.APIError(401, {"error": {"message": "API key not valid"}})

    class AuthErrorClient:
        def __init__(self, **_):
            self.models = AuthErrorModels()

    monkeypatch.setattr("app.services.llm_service.genai.Client", AuthErrorClient)
    p_auth = GeminiLLMProvider(api_key="dummy")
    with pytest.raises(LLMConfigurationError):
        p_auth.generate_grounded_answer("sys", "usr")

    class EmptyModels:
        def generate_content(self, **_):
            return SimpleNamespace(text="   ")

    class EmptyClient:
        def __init__(self, **_):
            self.models = EmptyModels()

    monkeypatch.setattr("app.services.llm_service.genai.Client", EmptyClient)
    p_empty = GeminiLLMProvider(api_key="dummy")
    with pytest.raises(LLMProviderError):
        p_empty.generate_grounded_answer("sys", "usr")


def test_gemini_provider_handles_429_retries_backoff_and_exhaustion(monkeypatch):
    sleeps = []
    monkeypatch.setattr("app.services.llm_service.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr("app.services.llm_service.random.uniform", lambda a, b: (a + b) / 2.0)

    class Flaky429Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_):
            self.calls += 1
            if self.calls == 1:
                raise genai_errors.APIError(
                    429,
                    {"error": {"message": "Quota exceeded. Please retry in 2.5s.", "status": "RESOURCE_EXHAUSTED"}},
                )
            return SimpleNamespace(text="Recovered after backoff: ₹1,000.")

    flaky_models = Flaky429Models()
    monkeypatch.setattr("app.services.llm_service.genai.Client", lambda **_: SimpleNamespace(models=flaky_models))
    p_retry = GeminiLLMProvider(
        api_key="dummy-secret-key",
        max_retries=2,
        retry_base_seconds=1.0,
        retry_max_seconds=5.0,
    )
    ans = p_retry.generate_grounded_answer("sys", "usr")
    assert ans == "Recovered after backoff: ₹1,000."
    assert flaky_models.calls == 2
    assert len(sleeps) == 1
    assert 2.5 <= sleeps[0] <= 5.0
    t_retry = p_retry.get_telemetry()
    assert t_retry["api_attempts"] == 2
    assert t_retry["successful_requests"] == 1
    assert t_retry["failed_requests"] == 0
    assert t_retry["retry_attempts"] == 1
    assert t_retry["rate_limit_429_errors"] == 1

    # Persistent quota exhaustion stops cleanly at max_retries + 1 calls without exposing credentials
    sleeps.clear()
    exhaust_calls = 0

    class Always429Models:
        def generate_content(self, **_):
            nonlocal exhaust_calls
            exhaust_calls += 1
            raise genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded. Please retry in 4s.", "status": "RESOURCE_EXHAUSTED"}},
            )

    monkeypatch.setattr("app.services.llm_service.genai.Client", lambda **_: SimpleNamespace(models=Always429Models()))
    p_fail = GeminiLLMProvider(
        api_key="super-secret-xyz",
        max_retries=2,
        retry_base_seconds=0.5,
        retry_max_seconds=6.0,
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        p_fail.generate_grounded_answer("sys", "usr")
    assert exhaust_calls == 3
    assert len(sleeps) == 2
    assert exc_info.value.retry_after_seconds == 4
    assert "super-secret-xyz" not in str(exc_info.value)
    t_fail = p_fail.get_telemetry()
    assert t_fail["api_attempts"] == 3
    assert t_fail["successful_requests"] == 0
    assert t_fail["failed_requests"] == 1
    assert t_fail["retry_attempts"] == 2
    assert t_fail["rate_limit_429_errors"] == 3

    # Transient 503 UNAVAILABLE errors also retry cleanly with backoff before succeeding or wrapping
    sleeps.clear()

    class Flaky503Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_):
            self.calls += 1
            if self.calls == 1:
                raise genai_errors.APIError(
                    503,
                    {"error": {"message": "This model is currently experiencing high demand.", "status": "UNAVAILABLE"}},
                )
            return SimpleNamespace(text="Recovered after 503: 7.50% p.a.")

    flaky_503 = Flaky503Models()
    monkeypatch.setattr("app.services.llm_service.genai.Client", lambda **_: SimpleNamespace(models=flaky_503))
    p_503 = GeminiLLMProvider(api_key="dummy-key", max_retries=2, retry_base_seconds=0.5, retry_max_seconds=4.0)
    assert p_503.generate_grounded_answer("sys", "usr") == "Recovered after 503: 7.50% p.a."
    assert flaky_503.calls == 2
    assert len(sleeps) == 1
    t_503 = p_503.get_telemetry()
    assert t_503["service_503_errors"] == 1
    assert t_503["retry_attempts"] == 1
    assert t_503["successful_requests"] == 1

    # Transient 500 INTERNAL server error also retries with backoff cleanly
    sleeps.clear()

    class Flaky500Models:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_):
            self.calls += 1
            if self.calls == 1:
                raise genai_errors.APIError(
                    500,
                    {"error": {"message": "Internal server error.", "status": "INTERNAL"}},
                )
            return SimpleNamespace(text="Recovered after 500: ₹1,000.")

    flaky_500 = Flaky500Models()
    monkeypatch.setattr("app.services.llm_service.genai.Client", lambda **_: SimpleNamespace(models=flaky_500))
    p_500 = GeminiLLMProvider(api_key="dummy-key", max_retries=2, retry_base_seconds=0.5, retry_max_seconds=4.0)
    assert p_500.generate_grounded_answer("sys", "usr") == "Recovered after 500: ₹1,000."
    assert flaky_500.calls == 2
    assert len(sleeps) == 1
    assert p_500.get_telemetry()["successful_requests"] == 1
