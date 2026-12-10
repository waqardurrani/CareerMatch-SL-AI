"""Groq provider (OpenAI-compatible API). Free-tier use depends on your Groq plan, so only models
named in GROQ_MODELS are ever used; use a key from a Free-plan organisation (no billing enabled)."""
from __future__ import annotations

import logging

import requests

from config import Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ModelUnavailable,
    ProviderStatus, ProviderUnavailable, RateLimited, RequestTooLarge, looks_like_daily_quota,
    parse_duration_seconds, safe_error_text,
)

log = logging.getLogger("careermatch.groq")
CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    name = "groq"
    display_name = "Groq (free plan)"

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self._s = settings
        self._session = session or requests.Session()

    @property
    def auto_model_id(self) -> str:
        return self._s.groq_models[0]

    def is_model_allowed(self, model: str) -> bool:
        return model in self._s.groq_models

    def list_available_models(self) -> list[ModelInfo]:
        return [ModelInfo(m, m, self.name, True) for m in self._s.groq_models]

    def get_provider_status(self) -> ProviderStatus:
        ok = bool(self._s.groq_api_key)
        return ProviderStatus(self.name, ok, "live", "Groq configured." if ok else "No Groq API key configured.")

    def check_connection(self) -> ProviderStatus:
        return self.get_provider_status()

    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None) -> LLMResponse:
        if not self.is_model_allowed(model):
            raise ModelUnavailable("That Groq model is not enabled for this deployment.")
        if not self._s.groq_api_key:
            raise InvalidApiKey("No Groq API key is configured.")
        payload = {"model": model, "messages": messages, "temperature": temperature,
                   "max_tokens": min(max_tokens, self._s.max_output_tokens),
                   "response_format": {"type": "json_object"}}
        headers = {"Authorization": f"Bearer {self._s.groq_api_key}", "Content-Type": "application/json"}
        timeout = timeout or self._s.llm_timeout_seconds
        for attempt in range(2):  # one retry only, and only to drop JSON mode if the model rejects it
            try:
                resp = self._session.post(CHAT_URL, headers=headers, json=payload, timeout=timeout)
            except requests.exceptions.Timeout:
                raise ProviderUnavailable("Groq took too long to respond.") from None
            except requests.exceptions.RequestException:
                raise ProviderUnavailable() from None
            if resp.status_code == 400 and attempt == 0 and "response_format" in payload:
                payload.pop("response_format")
                continue
            return self._handle(resp, model)
        raise ProviderUnavailable()

    def _handle(self, resp, model: str) -> LLMResponse:
        s = resp.status_code
        if s in (401, 403):
            raise InvalidApiKey("Groq rejected the configured API key.")
        if s == 404:
            raise ModelUnavailable()
        if s == 413:
            raise RequestTooLarge()
        if s == 429:
            text = safe_error_text(resp)
            retry = parse_duration_seconds(resp.headers.get("retry-after"))
            raise RateLimited(retry_after=retry, daily=looks_like_daily_quota(text))
        if s >= 500:
            raise ProviderUnavailable()
        if s >= 400:
            raise ProviderUnavailable("Groq rejected the request.")
        try:
            body = resp.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise InvalidModelResponse() from None
        if not isinstance(text, str) or not text.strip():
            raise InvalidModelResponse()
        h = resp.headers
        info = {}
        try:
            if h.get("x-ratelimit-remaining-tokens") is not None:
                info["remaining_tokens"] = int(float(h["x-ratelimit-remaining-tokens"]))
            if h.get("x-ratelimit-remaining-requests") is not None:
                info["remaining_requests"] = int(float(h["x-ratelimit-remaining-requests"]))
        except ValueError:
            info = {}
        reset = parse_duration_seconds(h.get("x-ratelimit-reset-tokens"))
        if reset is not None:
            info["reset_seconds"] = reset
        return LLMResponse(text, str(body.get("model") or model), self.name, body.get("usage") or {}, info)
