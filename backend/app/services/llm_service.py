"""Configurable LLM provider abstraction with official Google Gemini SDK support."""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from typing import Dict, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings

logger = logging.getLogger(__name__)

_RETRY_IN_SECONDS_RE = re.compile(
    r"(?:retry(?:\s+in|\s*after|Delay['\"]?\s*[:=]\s*['\"]?))\s*(\d+(?:\.\d+)?)\s*s?",
    re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Base error for LLM generation failures."""


class LLMConfigurationError(LLMError):
    """Raised when the configured LLM provider is missing credentials or invalid."""


class LLMTimeoutError(LLMError):
    """Raised when the upstream LLM request exceeds the configured timeout."""


class LLMRateLimitError(LLMError):
    """Raised when upstream LLM quota/rate limit (429 / RESOURCE_EXHAUSTED) remains exhausted after retries."""

    def __init__(self, message: str, retry_after_seconds: Optional[int] = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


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

    def reset_telemetry(self) -> None:
        """Reset upstream API call/retry/error telemetry counters."""
        self._telemetry = {
            "api_attempts": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "retry_attempts": 0,
            "rate_limit_429_errors": 0,
            "service_503_errors": 0,
            "timeout_errors": 0,
            "other_errors": 0,
        }

    def get_telemetry(self) -> Dict[str, int]:
        """Return a snapshot dictionary of upstream API telemetry counters."""
        if not hasattr(self, "_telemetry"):
            self.reset_telemetry()
        return dict(self._telemetry)


class GeminiLLMProvider(BaseLLMProvider):
    """Official google-genai SDK provider for Gemini models."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        max_retries: int = 3,
        retry_base_seconds: float = 1.5,
        retry_max_seconds: float = 12.0,
    ) -> None:
        self.provider_name = "gemini"
        self.model_name = model_name
        self._api_key = (api_key or "").strip()
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max(0, max_retries)
        self.retry_base_seconds = max(0.1, retry_base_seconds)
        self.retry_max_seconds = max(self.retry_base_seconds, retry_max_seconds)
        self._client: genai.Client | None = None
        self._telemetry_lock = threading.Lock()
        self.reset_telemetry()

    def _inc_telemetry(self, key: str, delta: int = 1) -> None:
        with self._telemetry_lock:
            if not hasattr(self, "_telemetry"):
                self.reset_telemetry()
            self._telemetry[key] = self._telemetry.get(key, 0) + delta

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

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        msg = str(exc).lower()
        return code == 429 or "RESOURCE_EXHAUSTED" in status_str or "resource_exhausted" in msg or "429" in msg

    @staticmethod
    def _is_transient_server_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        msg = str(exc).lower()
        return (
            code in {500, 502, 503}
            or "UNAVAILABLE" in status_str
            or "INTERNAL" in status_str
            or "high demand" in msg
            or "overloaded" in msg
        )

    def _extract_retry_after(self, exc: Exception) -> Optional[float]:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if headers:
            header_val = headers.get("Retry-After") or headers.get("retry-after")
            if header_val:
                try:
                    return max(0.1, float(header_val))
                except ValueError:
                    pass
        match = _RETRY_IN_SECONDS_RE.search(str(exc))
        if match:
            try:
                return max(0.1, float(match.group(1)))
            except ValueError:
                return None
        return None

    def _compute_backoff_delay(self, attempt: int, hinted_seconds: Optional[float]) -> float:
        exp_cap = min(self.retry_max_seconds, self.retry_base_seconds * (2 ** attempt))
        jittered = random.uniform(exp_cap * 0.5, exp_cap)
        if hinted_seconds is not None:
            return min(self.retry_max_seconds, max(jittered, hinted_seconds))
        return jittered

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        last_rate_limit_hint: Optional[int] = None
        for attempt in range(self.max_retries + 1):
            try:
                self._inc_telemetry("api_attempts")
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    self._inc_telemetry("other_errors")
                    self._inc_telemetry("failed_requests")
                    raise LLMProviderError("The AI service returned an empty response.")
                self._inc_telemetry("successful_requests")
                return text
            except TimeoutError as exc:
                self._inc_telemetry("timeout_errors")
                self._inc_telemetry("failed_requests")
                logger.error("Gemini API request timed out after %.1fs", self.timeout_seconds)
                raise LLMTimeoutError(
                    "The AI assistant timed out while generating a response. Please retry."
                ) from exc
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", "unknown")
                if code in {401, 403}:
                    self._inc_telemetry("other_errors")
                    self._inc_telemetry("failed_requests")
                    logger.error("Gemini API authentication failure (status %s)", code)
                    raise LLMConfigurationError(
                        "Gemini API authentication failed. Please verify server configuration."
                    ) from exc
                if self._is_rate_limit_error(exc):
                    self._inc_telemetry("rate_limit_429_errors")
                    hinted = self._extract_retry_after(exc)
                    last_rate_limit_hint = max(1, round(hinted)) if hinted else None
                    if attempt < self.max_retries:
                        self._inc_telemetry("retry_attempts")
                        delay = self._compute_backoff_delay(attempt, hinted)
                        logger.warning(
                            "Gemini API rate-limited (429); retrying attempt %d/%d in %.2fs",
                            attempt + 1,
                            self.max_retries,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    self._inc_telemetry("failed_requests")
                    logger.error("Gemini API rate limit persisted after %d retries", self.max_retries)
                    raise LLMRateLimitError(
                        "The AI service is temporarily rate-limited. Please wait a moment and try again.",
                        retry_after_seconds=last_rate_limit_hint,
                    ) from exc
                if self._is_transient_server_error(exc):
                    self._inc_telemetry("service_503_errors")
                    if attempt < self.max_retries:
                        self._inc_telemetry("retry_attempts")
                        delay = self._compute_backoff_delay(attempt, None)
                        logger.warning(
                            "Gemini API temporarily unavailable (%s); retrying attempt %d/%d in %.2fs",
                            code,
                            attempt + 1,
                            self.max_retries,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    self._inc_telemetry("failed_requests")
                    logger.error("Gemini API remained unavailable (%s) after %d retries", code, self.max_retries)
                    raise LLMProviderError("Unable to generate a response from the AI service right now.") from exc
                if code in {408, 504} or "timeout" in str(exc).lower() or "deadline" in str(exc).lower():
                    self._inc_telemetry("timeout_errors")
                    self._inc_telemetry("failed_requests")
                    logger.error("Gemini API timeout error (code %s)", code)
                    raise LLMTimeoutError("The AI assistant request timed out. Please retry.") from exc
                self._inc_telemetry("other_errors")
                self._inc_telemetry("failed_requests")
                logger.error("Gemini API returned error code %s", code)
                raise LLMProviderError("Unable to generate a response from the AI service right now.") from exc
            except LLMError:
                raise
            except Exception as exc:
                msg_lower = str(exc).lower()
                if "timeout" in msg_lower or "timed out" in msg_lower:
                    self._inc_telemetry("timeout_errors")
                    self._inc_telemetry("failed_requests")
                    logger.error("Gemini transport timeout: %s", type(exc).__name__)
                    raise LLMTimeoutError(
                        "The AI assistant timed out while generating a response. Please retry."
                    ) from exc
                self._inc_telemetry("other_errors")
                self._inc_telemetry("failed_requests")
                logger.error("Unexpected Gemini provider failure: %s", type(exc).__name__)
                raise LLMProviderError("Unable to generate a response from the AI service right now.") from exc

        self._inc_telemetry("failed_requests")

        raise LLMRateLimitError(
            "The AI service is temporarily rate-limited. Please wait a moment and try again.",
            retry_after_seconds=last_rate_limit_hint,
        )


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
            max_retries=settings.llm_max_retries,
            retry_base_seconds=settings.llm_retry_base_seconds,
            retry_max_seconds=settings.llm_retry_max_seconds,
        )
    raise LLMConfigurationError(f"Unsupported LLM_PROVIDER: '{settings.llm_provider}'.")
