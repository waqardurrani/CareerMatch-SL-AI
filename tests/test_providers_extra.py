import pytest
import requests

from config import Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, ModelUnavailable, ProviderUnavailable, RateLimited, RequestTooLarge,
    parse_duration_seconds,
)
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider

MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._b, self.headers = status, body if body is not None else {}, headers or {}
    def json(self): return self._b


def groq(**kw):
    return GroqProvider(Settings(groq_api_key="gsk-test", **kw))


def gemini(**kw):
    return GeminiProvider(Settings(gemini_api_key="g-test", **kw))


def test_duration_parsing():
    assert parse_duration_seconds("7.66s") == pytest.approx(7.66)
    assert parse_duration_seconds("2m59.56s") == pytest.approx(179.56)
    assert parse_duration_seconds("1h2m3s") == 3723 and parse_duration_seconds("250ms") == 0.25
    assert parse_duration_seconds("12") == 12 and parse_duration_seconds("") is None and parse_duration_seconds("abc") is None


def test_groq_success_reads_rate_headers_and_uses_json_mode(monkeypatch):
    p, seen = groq(), {}
    def post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, auth=headers["Authorization"], body=json)
        return Resp(200, {"choices": [{"message": {"content": "{}"}}], "model": "llama-3.3-70b-versatile", "usage": {"total_tokens": 77}},
                    {"x-ratelimit-remaining-tokens": "11000", "x-ratelimit-remaining-requests": "990", "x-ratelimit-reset-tokens": "1m2.5s"})
    monkeypatch.setattr(p._session, "post", post)
    r = p.generate(MSG, "llama-3.3-70b-versatile", 9999)
    assert r.rate_info == {"remaining_tokens": 11000, "remaining_requests": 990, "reset_seconds": 62.5}
    assert seen["url"].startswith("https://api.groq.com/") and seen["body"]["max_tokens"] == 2500
    assert seen["body"]["response_format"] == {"type": "json_object"} and r.usage["total_tokens"] == 77


def test_groq_drops_json_mode_once_if_rejected(monkeypatch):
    p, bodies = groq(), []
    def post(url, headers=None, json=None, timeout=None):
        bodies.append(dict(json))
        return Resp(400) if "response_format" in json else Resp(200, {"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(p._session, "post", post)
    assert p.generate(MSG, "llama-3.3-70b-versatile", 100).text == "ok" and len(bodies) == 2


@pytest.mark.parametrize("status,exc", [(401, InvalidApiKey), (404, ModelUnavailable), (413, RequestTooLarge),
                                        (429, RateLimited), (503, ProviderUnavailable)])
def test_groq_errors(monkeypatch, status, exc):
    p = groq()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: Resp(status, {"error": {"message": "Rate limit reached for tokens per day (TPD)"}}, {"retry-after": "12"}))
    with pytest.raises(exc) as e:
        p.generate(MSG, "llama-3.3-70b-versatile", 100)
    if exc is RateLimited:
        assert e.value.retry_after == 12 and e.value.daily is True


def test_groq_only_configured_models_and_key_required(monkeypatch):
    p = groq()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(ModelUnavailable):
        p.generate(MSG, "some/other-model", 100)
    with pytest.raises(InvalidApiKey):
        GroqProvider(Settings()).generate(MSG, "llama-3.3-70b-versatile", 100)
    assert not GroqProvider(Settings()).get_provider_status().available and "gsk-test" not in repr(Settings(groq_api_key="gsk-test"))


def test_gemini_request_shape_and_success(monkeypatch):
    p, seen = gemini(), {}
    def post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, headers=headers, body=json)
        return Resp(200, {"candidates": [{"content": {"parts": [{"text": "{\"a\":1}"}, {"text": "hidden", "thought": True}]}}],
                          "usageMetadata": {"totalTokenCount": 321}})
    monkeypatch.setattr(p._session, "post", post)
    r = p.generate(MSG, "gemini-3.5-flash-lite", 2500)
    assert r.text == '{"a":1}' and r.usage["total_tokens"] == 321
    assert seen["url"].endswith("/gemini-3.5-flash-lite:generateContent") and "key=" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "g-test"
    b = seen["body"]
    assert b["systemInstruction"]["parts"][0]["text"] == "sys" and b["contents"][0]["role"] == "user"
    assert b["generationConfig"]["responseMimeType"] == "application/json" and b["generationConfig"]["maxOutputTokens"] == 5000


@pytest.mark.parametrize("status,body,exc", [
    (400, {"error": {"message": "API key not valid"}}, InvalidApiKey), (403, {}, InvalidApiKey), (404, {}, ModelUnavailable),
    (429, {"error": {"details": [{"retryDelay": "34s"}]}}, RateLimited), (500, {}, ProviderUnavailable),
])
def test_gemini_errors(monkeypatch, status, body, exc):
    p = gemini()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: Resp(status, body))
    with pytest.raises(exc) as e:
        p.generate(MSG, "gemini-3.5-flash-lite", 100)
    if exc is RateLimited:
        assert e.value.retry_after == 34


def test_gemini_blocked_or_empty_candidates(monkeypatch):
    p = gemini()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: Resp(200, {"promptFeedback": {"blockReason": "SAFETY"}}))
    with pytest.raises(InvalidModelResponse):
        p.generate(MSG, "gemini-3.5-flash-lite", 100)


def test_timeouts_become_unavailable(monkeypatch):
    for p, model in ((groq(), "llama-3.3-70b-versatile"), (gemini(), "gemini-3.5-flash-lite")):
        monkeypatch.setattr(p._session, "post", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.Timeout()))
        with pytest.raises(ProviderUnavailable):
            p.generate(MSG, model, 100)


def test_settings_provider_selection(monkeypatch):
    from config import load_settings
    for k in ("OPENROUTER_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "GROQ_MODELS"):
        monkeypatch.delenv(k, raising=False)
    assert load_settings().configured_providers == ()
    monkeypatch.setenv("GROQ_API_KEY", "a"); monkeypatch.setenv("GOOGLE_API_KEY", "b"); monkeypatch.setenv("OPENROUTER_API_KEY", "c")
    assert set(load_settings().configured_providers) == {"groq", "gemini", "openrouter"}
    monkeypatch.setenv("LLM_PROVIDER", "groq,gemini")
    assert set(load_settings().configured_providers) == {"groq", "gemini"}
    monkeypatch.setenv("GROQ_MODELS", "m-a, m-b")
    assert load_settings().groq_models == ("m-a", "m-b")
