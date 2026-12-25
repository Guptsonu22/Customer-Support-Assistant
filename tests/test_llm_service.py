"""Tests for GeminiLLMProvider SDK initialization, model configuration, timeout, and errors."""

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.config import Settings
from app.services.llm_service import (
    GeminiLLMProvider,
    LLMConfigurationError,
    LLMProviderError,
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
