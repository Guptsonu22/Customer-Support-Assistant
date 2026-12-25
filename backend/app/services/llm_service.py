"""Configurable LLM provider abstraction with official Google Gemini SDK support."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base error for LLM generation failures."""


class LLMConfigurationError(LLMError):
    """Raised when the configured LLM provider is missing credentials or invalid."""


class LLMTimeoutError(LLMError):
    """Raised when the upstream LLM request exceeds the configured timeout."""


class LLMProviderError(LLMError):
    """Raised when the upstream LLM API returns an unexpected error."""


class BaseLLMProvider(ABC):
    """Abstract interface so FinBase can swap LLM providers without touching RAG orchestration."""

    provider_name: str
    model_name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if credentials and configuration are ready for inference."""

    @abstractmethod
    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a grounded customer support response given system rules and context prompt."""


class GeminiLLMProvider(BaseLLMProvider):
    """Official google-genai SDK provider for Gemini models."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
    ) -> None:
        self.provider_name = "gemini"
        self.model_name = model_name
        self._api_key = (api_key or "").strip()
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._client: genai.Client | None = None

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if not self._api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in backend/.env to enable Gemini responses."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=max(1000, int(self.timeout_seconds * 1000))),
            )
        return self._client

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
        except TimeoutError as exc:
            logger.error("Gemini API request timed out after %.1fs", self.timeout_seconds)
            raise LLMTimeoutError("The AI assistant timed out while generating a response. Please retry.") from exc
        except genai_errors.APIError as exc:
            logger.error("Gemini API returned error code %s", getattr(exc, "code", "unknown"))
            if getattr(exc, "code", None) in {401, 403}:
                raise LLMConfigurationError("Gemini API authentication failed. Please verify GEMINI_API_KEY.") from exc
            if getattr(exc, "code", None) in {408, 504} or "timeout" in str(exc).lower() or "deadline" in str(exc).lower():
                raise LLMTimeoutError("The AI assistant request timed out. Please retry.") from exc
            raise LLMProviderError("Unable to generate a response from the AI service right now.") from exc
        except Exception as exc:
            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                logger.error("Gemini transport timeout: %s", type(exc).__name__)
                raise LLMTimeoutError("The AI assistant timed out while generating a response. Please retry.") from exc
            logger.error("Unexpected Gemini provider failure: %s", type(exc).__name__)
            raise LLMProviderError("Unable to generate a response from the AI service right now.") from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMProviderError("The AI service returned an empty response.")
        return text


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Instantiate the configured LLM provider from application settings."""
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    raise LLMConfigurationError(f"Unsupported LLM_PROVIDER: '{settings.llm_provider}'.")
