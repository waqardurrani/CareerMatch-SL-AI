"""Google Gemini provider (Gemini Developer API, generateContent). Free-tier use depends on your Google
AI Studio project having no billing enabled; only models in GEMINI_MODELS are ever used. Which models a
project may call changes over time, so a 404 simply makes the pool try the next configured model."""
from __future__ import annotations

import requests

from config import Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ModelUnavailable,
    ProviderStatus, ProviderUnavailable, RateLimited, looks_like_daily_quota, safe_error_text,
)

BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiProvider(LLMProvider):
    name = "gemini"
    display_name = "Google Gemini (free tier)"

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self._s = settings
        self._session = session or requests.Session()

    @property
    def auto_model_id(self) -> str:
        return self._s.gemini_models[0]

    def is_model_allowed(self, model: str) -> bool:
        return model in self._s.gemini_models

    def list_available_models(self) -> list[ModelInfo]:
        return [ModelInfo(m, m, self.name, True) for m in self._s.gemini_models]

    def get_provider_status(self) -> ProviderStatus:
        ok = bool(self._s.gemini_api_key)
        return ProviderStatus(self.name, ok, "live", "Gemini configured." if ok else "No Gemini API key configured.")

    def check_connection(self) -> ProviderStatus:
        return self.get_provider_status()

    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None) -> LLMResponse:
        if not self.is_model_allowed(model):
            raise ModelUnavailable("That Gemini model is not enabled for this deployment.")
        if not self._s.gemini_api_key:
            raise InvalidApiKey("No Gemini API key is configured.")
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        # Gemini "thinking" tokens count against maxOutputTokens, so allow headroom.
        cap = min(max(max_tokens, self._s.max_output_tokens) * 2, 8192)
        body = {"contents": contents,
                "generationConfig": {"maxOutputTokens": cap, "temperature": temperature,
                                     "responseMimeType": "application/json"}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        headers = {"x-goog-api-key": self._s.gemini_api_key, "Content-Type": "application/json"}
        try:
            resp = self._session.post(f"{BASE}/{model}:generateContent", headers=headers, json=body,
                                      timeout=timeout or self._s.llm_timeout_seconds)
        except requests.exceptions.Timeout:
            raise ProviderUnavailable("Gemini took too long to respond.") from None
        except requests.exceptions.RequestException:
            raise ProviderUnavailable() from None
        return self._handle(resp, model)

    def _handle(self, resp, model: str) -> LLMResponse:
        s = resp.status_code
        if s in (401, 403):
            raise InvalidApiKey("Gemini rejected the configured API key.")
        if s == 400:
            if "api key" in safe_error_text(resp).lower():
                raise InvalidApiKey("Gemini rejected the configured API key.")
            raise ProviderUnavailable("Gemini rejected the request.")
        if s == 404:
            raise ModelUnavailable()
        if s == 429:
            raise RateLimited(retry_after=_retry_delay(resp), daily=looks_like_daily_quota(safe_error_text(resp)))
        if s >= 500:
            raise ProviderUnavailable()
        if s >= 400:
            raise ProviderUnavailable("Gemini rejected the request.")
        try:
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (ValueError, KeyError, IndexError, TypeError):
            raise InvalidModelResponse() from None
        if not text.strip():
            raise InvalidModelResponse()
        usage = data.get("usageMetadata") or {}
        return LLMResponse(text, model, self.name, {"total_tokens": usage.get("totalTokenCount")})


def _retry_delay(resp) -> float | None:
    """Gemini reports waits as RetryInfo ('retryDelay': '34s') inside error.details."""
    try:
        for d in resp.json().get("error", {}).get("details", []):
            if "retryDelay" in d:
                from providers.base_provider import parse_duration_seconds
                return parse_duration_seconds(d["retryDelay"])
    except Exception:  # noqa: BLE001
        pass
    return None
