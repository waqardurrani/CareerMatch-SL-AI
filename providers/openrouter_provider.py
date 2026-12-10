"""OpenRouter provider (OpenAI-compatible chat completions) restricted to FREE models only."""
from __future__ import annotations

import logging
import time

import requests

from config import ALLOWED_FREE_ROUTERS, Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ModelUnavailable,
    PaidModelBlocked, ProviderStatus, ProviderUnavailable, RateLimited, looks_like_daily_quota, safe_error_text,
)

log = logging.getLogger("careermatch.openrouter")
API_BASE = "https://openrouter.ai/api/v1"
CHAT_URL = f"{API_BASE}/chat/completions"
MODELS_URL = f"{API_BASE}/models"


def is_free_model_id(model_id: str) -> bool:
    """A model is allowed only if it is a ':free' variant or a documented free router."""
    mid = (model_id or "").strip()
    return mid.endswith(":free") or mid in ALLOWED_FREE_ROUTERS


def _pricing_is_zero(pricing: dict | None) -> bool:
    if not pricing:
        return False
    try:
        return all(float(pricing.get(k, 0) or 0) == 0 for k in ("prompt", "completion", "request", "image"))
    except (TypeError, ValueError):
        return False


class OpenRouterProvider(LLMProvider):
    name = "openrouter"
    display_name = "OpenRouter (free models)"

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self._s = settings
        self._session = session or requests.Session()

    # -- helpers -----------------------------------------------------------------
    def _headers(self) -> dict:
        h = {"Authorization": f"Bearer {self._s.openrouter_api_key}", "Content-Type": "application/json",
             "X-Title": self._s.openrouter_app_title}
        if self._s.openrouter_app_url:
            h["HTTP-Referer"] = self._s.openrouter_app_url
        return h

    @property
    def auto_model_id(self) -> str:
        return self._s.openrouter_auto_model

    def is_model_allowed(self, model: str) -> bool:
        return is_free_model_id(model)

    # -- interface ---------------------------------------------------------------
    def list_available_models(self) -> list[ModelInfo]:
        try:
            resp = self._session.get(MODELS_URL, timeout=10)
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except Exception as exc:  # network / JSON problems -> let the registry fall back
            log.warning("Model catalog unavailable (%s)", type(exc).__name__)
            raise ProviderUnavailable("The model catalog could not be retrieved.") from None
        models: list[ModelInfo] = []
        for m in data:
            mid = str(m.get("id", ""))
            if not (is_free_model_id(mid) or (_pricing_is_zero(m.get("pricing")) and mid.endswith(":free"))):
                continue
            if "embed" in mid.lower():
                continue
            arch = m.get("architecture") or {}
            outs = arch.get("output_modalities") or ["text"]
            if "text" not in outs:
                continue
            models.append(ModelInfo(mid, str(m.get("name") or mid), self.name, True, m.get("context_length")))
        models.sort(key=lambda x: -(x.context_length or 0))
        return models[:30]

    def check_connection(self) -> ProviderStatus:
        if not self._s.has_api_key:
            return ProviderStatus(self.name, False, "live", "No OpenRouter API key is configured.")
        try:
            r = self._session.get(f"{API_BASE}/key", headers=self._headers(), timeout=8)
        except requests.exceptions.RequestException:
            return ProviderStatus(self.name, False, "live", "OpenRouter could not be reached.")
        if r.status_code in (401, 403):
            return ProviderStatus(self.name, False, "live", "The configured API key was rejected.")
        if r.status_code >= 500:
            return ProviderStatus(self.name, False, "live", "OpenRouter is temporarily unavailable.")
        return ProviderStatus(self.name, True, "live", "Connected to OpenRouter (free models only).")

    def get_provider_status(self) -> ProviderStatus:
        if not self._s.has_api_key:
            return ProviderStatus(self.name, False, "live", "No OpenRouter API key configured.")
        return ProviderStatus(self.name, True, "live", "OpenRouter configured (free models only).")

    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None) -> LLMResponse:
        if not is_free_model_id(model):
            raise PaidModelBlocked()
        if not self._s.has_api_key:
            raise InvalidApiKey("No OpenRouter API key is configured. Use the mock provider or ask the administrator.")
        payload = {"model": model, "messages": messages, "max_tokens": min(max_tokens, self._s.max_output_tokens),
                   "temperature": temperature}
        timeout = timeout or self._s.llm_timeout_seconds
        last_exc: Exception | None = None
        for attempt in range(2):  # at most ONE retry, never indefinite
            try:
                resp = self._session.post(CHAT_URL, headers=self._headers(), json=payload, timeout=timeout)
            except requests.exceptions.Timeout:
                raise ProviderUnavailable("The AI model took too long to respond. Please try again.") from None
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                raise ProviderUnavailable() from None
            status = resp.status_code
            if status == 429 and attempt == 0:
                wait = _retry_after(resp)
                if wait is not None and wait <= 5:
                    time.sleep(wait)
                    continue
            return self._handle(resp, model)
        raise ProviderUnavailable() from last_exc

    def _handle(self, resp: requests.Response, model: str) -> LLMResponse:
        status = resp.status_code
        if status in (401, 403):
            raise InvalidApiKey()
        if status == 402:
            raise ModelUnavailable("This model would require paid credits and was blocked. Choose another free model.")
        if status == 404:
            raise ModelUnavailable()
        if status == 429:
            raise RateLimited(retry_after=_retry_after(resp), daily=looks_like_daily_quota(safe_error_text(resp)))
        if status in (408, 502, 503, 504) or status >= 500:
            raise ProviderUnavailable()
        if status >= 400:
            raise ProviderUnavailable("The AI provider rejected the request. Try another model.")
        try:
            body = resp.json()
        except ValueError:
            raise InvalidModelResponse() from None
        if isinstance(body, dict) and body.get("error"):
            code = (body["error"] or {}).get("code")
            if code == 429:
                raise RateLimited(retry_after=_retry_after(resp))
            if code in (401, 403):
                raise InvalidApiKey()
            if code in (402, 404):
                raise ModelUnavailable()
            raise ProviderUnavailable()
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise InvalidModelResponse() from None
        if not isinstance(text, str) or not text.strip():
            raise InvalidModelResponse()
        used = str(body.get("model") or model)
        if not is_free_model_id(used):
            log.warning("Free router served a non-:free model id; check OpenRouter configuration")
        return LLMResponse(text=text, model=used, provider=self.name, usage=body.get("usage") or {})


def _retry_after(resp: requests.Response) -> float | None:
    try:
        return float(resp.headers.get("Retry-After", ""))
    except ValueError:
        return None
