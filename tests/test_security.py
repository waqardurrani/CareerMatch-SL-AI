import socket
import time

import pytest
import requests

from providers.base_provider import (
    InvalidApiKey, ModelUnavailable, PaidModelBlocked, ProviderUnavailable, RateLimited,
)
from providers.model_registry import AUTO_VALUE, ModelRegistry
from providers.openrouter_provider import OpenRouterProvider, is_free_model_id
from providers.mock_provider import MockProvider
from config import Settings
from security import input_validation as iv
from security.rate_limiter import RateLimitExceeded, RateLimiter
from security.privacy import TempFileManager, PRIVACY_NOTICE


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/admin", "https://localhost/x", "https://10.0.0.5/a", "https://192.168.1.1/",
    "https://169.254.169.254/latest/meta-data", "https://[::1]/", "https://[::ffff:127.0.0.1]/",
    "https://user:pass@example.com/", "ftp://example.com/file", "https://intranet.local/job",
    "https://example.com:8080/job", "https://100.64.0.1/",
])
def test_ssrf_and_invalid_urls_rejected(url):
    with pytest.raises(iv.ValidationError):
        iv.validate_public_url(url)


def test_domain_resolving_to_private_ip_blocked(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 443))])
    with pytest.raises(iv.UnsafeUrlError):
        iv.validate_public_url("https://evil.example.com/job")


def test_public_url_upgraded_to_https(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])
    assert iv.validate_public_url("http://example.com/jobs/1") == "https://example.com/jobs/1"
    assert iv.validate_public_url("example.com/jobs/1") == "https://example.com/jobs/1"


def test_empty_and_garbage_urls():
    for bad in ("", "not a url", "https://"):
        with pytest.raises(iv.ValidationError):
            iv.validate_public_url(bad)


def test_linkedin_never_fetched(monkeypatch):
    called = []
    monkeypatch.setattr(requests, "get", lambda *a, **k: called.append(1))
    with pytest.raises(iv.LinkedInUrlError) as e:
        iv.fetch_job_page("https://www.linkedin.com/jobs/view/123")
    assert "paste" in str(e.value).lower() and not called


class FakeResp:
    def __init__(self, status=200, body=b"", headers=None):
        self.status_code, self._body, self.headers, self.encoding = status, body, headers or {"Content-Type": "text/html"}, "utf-8"
        self.is_redirect = status in (301, 302, 307, 308)

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def close(self): pass


@pytest.fixture
def public_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 443))])


def test_fetch_converts_html_to_text(monkeypatch, public_dns):
    html = b"<html><head><title>x</title><script>alert(1)</script></head><body><h1>Site Engineer</h1><ul><li>AutoCAD experience required</li></ul><p>" + b"Responsibilities include design reviews. " * 5 + b"</p></body></html>"
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(200, html))
    text = iv.fetch_job_page("https://example.com/job")
    assert "Site Engineer" in text and "AutoCAD" in text and "alert" not in text


def test_redirect_to_private_ip_blocked(monkeypatch, public_dns):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(302, headers={"Location": "https://169.254.169.254/"}))
    with pytest.raises(iv.UnsafeUrlError):
        iv.fetch_job_page("https://example.com/job")


def test_too_many_redirects_and_oversize(monkeypatch, public_dns):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(302, headers={"Location": "https://example.com/next"}))
    with pytest.raises(iv.ValidationError):
        iv.fetch_job_page("https://example.com/job")
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(200, b"a" * 5000))
    with pytest.raises(iv.ValidationError):
        iv.fetch_job_page("https://example.com/job", max_bytes=1000)


def test_fetch_timeout_message(monkeypatch, public_dns):
    def boom(*a, **k): raise requests.exceptions.Timeout()
    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(iv.ValidationError) as e:
        iv.fetch_job_page("https://example.com/job")
    assert "paste" in str(e.value).lower()


def test_access_code():
    assert iv.check_access_code("", "") and iv.check_access_code("abc", "abc")
    assert not iv.check_access_code("abd", "abc") and not iv.check_access_code(None, "abc")


# ------------------------------------------------------------------ rate limiting
def test_rate_limit_per_client_and_window():
    rl = RateLimiter(2, 60, 100, 1)
    rl.check("a", now=0); rl.check("a", now=1)
    with pytest.raises(RateLimitExceeded):
        rl.check("a", now=2)
    rl.check("b", now=2)
    rl.check("a", now=70)  # window elapsed


def test_global_budget_and_concurrency():
    rl = RateLimiter(10, 60, 2, 1)
    rl.check("a", now=0); rl.check("b", now=0)
    with pytest.raises(RateLimitExceeded):
        rl.check("c", now=1)
    assert rl.acquire_slot(0.01) and not rl.acquire_slot(0.01)
    rl.release_slot()
    assert rl.acquire_slot(0.01)


# ------------------------------------------------------------------ free-model enforcement
def test_free_model_rules():
    assert is_free_model_id("meta-llama/llama-3.3-70b-instruct:free") and is_free_model_id("openrouter/free")
    for paid in ("openai/gpt-4o", "anthropic/claude-sonnet-4", "openrouter/auto", "x:free-not", ""):
        assert not is_free_model_id(paid)


def _provider(**kw):
    return OpenRouterProvider(Settings(openrouter_api_key="sk-test", **kw))


def test_paid_model_blocked_before_any_request(monkeypatch):
    p = _provider()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: pytest.fail("network call for paid model"))
    with pytest.raises(PaidModelBlocked):
        p.generate([{"role": "user", "content": "x"}], "openai/gpt-4o", 100)


def test_registry_never_resolves_to_paid():
    reg = ModelRegistry(_provider(), Settings(openrouter_api_key="k"))
    assert reg.resolve("openai/gpt-4o") == "openrouter/free" and reg.resolve(AUTO_VALUE) == "openrouter/free"
    assert reg.resolve("foo/bar:free") == "foo/bar:free"


def test_catalog_filters_to_free(monkeypatch):
    p = _provider()
    data = {"data": [{"id": "a/b:free", "name": "AB", "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"}},
                     {"id": "c/d", "name": "CD", "pricing": {"prompt": "0.001", "completion": "0.002"}},
                     {"id": "e/f:free", "name": "EF", "context_length": 32000, "architecture": {"output_modalities": ["image"]}}]}
    class R:
        def raise_for_status(self): pass
        def json(self): return data
    monkeypatch.setattr(p._session, "get", lambda *a, **k: R())
    assert [m.id for m in p.list_available_models()] == ["a/b:free"]


def test_registry_falls_back_when_catalog_down(monkeypatch):
    p = _provider()
    monkeypatch.setattr(p._session, "get", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ConnectionError()))
    reg = ModelRegistry(p, Settings(openrouter_api_key="k", openrouter_fallback_models=("ok/model:free", "paid/model")))
    assert [m.id for m in reg.models()] == ["ok/model:free"] and not reg.catalog_ok


class R2:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._b, self.headers = status, body or {}, headers or {}
    def json(self): return self._b


@pytest.mark.parametrize("status,exc", [(401, InvalidApiKey), (429, RateLimited), (404, ModelUnavailable),
                                        (402, ModelUnavailable), (503, ProviderUnavailable)])
def test_http_errors_map_to_friendly_exceptions(monkeypatch, status, exc):
    p = _provider()
    monkeypatch.setattr(p._session, "post", lambda *a, **k: R2(status))
    with pytest.raises(exc):
        p.generate([{"role": "user", "content": "x"}], "openrouter/free", 100)


def test_429_retries_once_only(monkeypatch):
    p = _provider(); calls = []
    def post(*a, **k): calls.append(1); return R2(429, headers={"Retry-After": "0"})
    monkeypatch.setattr(p._session, "post", post)
    with pytest.raises(RateLimited):
        p.generate([{"role": "user", "content": "x"}], "openrouter/free", 100)
    assert len(calls) == 2


def test_timeout_and_success_and_token_cap(monkeypatch):
    p = _provider(max_output_tokens=500); seen = {}
    def post(url, headers=None, json=None, timeout=None):
        seen.update(json=json, timeout=timeout)
        return R2(200, {"choices": [{"message": {"content": "hello"}}], "model": "x/y:free"})
    monkeypatch.setattr(p._session, "post", post)
    r = p.generate([{"role": "user", "content": "x"}], "openrouter/free", 99999)
    assert r.text == "hello" and seen["json"]["max_tokens"] == 500 and seen["timeout"] == 90
    monkeypatch.setattr(p._session, "post", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.Timeout()))
    with pytest.raises(ProviderUnavailable):
        p.generate([{"role": "user", "content": "x"}], "openrouter/free", 100)


def test_no_api_key_is_reported_without_leaking():
    p = OpenRouterProvider(Settings())
    assert not p.get_provider_status().available
    assert "sk-" not in repr(Settings(openrouter_api_key="sk-secret"))


def test_mock_provider_needs_no_key_and_never_networks(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("network"))
    assert MockProvider().get_provider_status().mode == "mock"


# ------------------------------------------------------------------ privacy & temp files
def test_privacy_notice_content():
    low = PRIVACY_NOTICE.lower()
    assert "external" in low and "retention" in low and "cannot guarantee" in low


def test_temp_files_cleaned(tmp_path):
    tm = TempFileManager(ttl_seconds=60, base_dir=str(tmp_path / "t"))
    path = tm.write_bytes("CV Report.docx", b"data")
    assert tm.list_files()
    assert tm.cleanup_expired(now=time.time() + 10_000) == 1
    assert not tm.list_files()
    tm.write_bytes("../../evil.docx", b"x")
    assert all(str(f).startswith(str(tm.base)) for f in tm.list_files())
    tm.cleanup_all()
    assert not (tmp_path / "t").exists()


def test_logging_does_not_contain_cv_text(engine, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    engine.analyse("Site Engineer\nRequirements:\n- AutoCAD", "Zed Unique\nUNIQUE-CV-MARKER AutoCAD design", "Acme", "", "m")
    assert "UNIQUE-CV-MARKER" not in caplog.text
