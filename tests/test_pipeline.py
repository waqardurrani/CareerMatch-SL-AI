import pytest

from config import Settings
from core.pipeline import (
    JOB_PASTE, JOB_URL, AppContext, FormInput, UserFacingError, build_provider, regenerate_letter, run_full,
)
from providers.base_provider import RateLimited
from providers.mock_provider import MockProvider
from providers.provider_pool import ProviderPool
from tests.sample_data import SAMPLES


def form(key="engineering", **kw):
    job, cv = SAMPLES[key]
    base = dict(job_text=job, profile_text=cv, company="Northwind Energy", acknowledged=True)
    base.update(kw)
    return FormInput(**base)


@pytest.fixture
def ctx():
    return AppContext(Settings(), MockProvider())


def test_build_provider_modes():
    assert isinstance(build_provider(Settings()), MockProvider)
    assert isinstance(build_provider(Settings(llm_provider="mock", groq_api_key="x")), MockProvider)
    pool = build_provider(Settings(groq_api_key="x", gemini_api_key="y"))
    assert isinstance(pool, ProviderPool) and set(pool.providers) == {"groq", "gemini"}
    only = build_provider(Settings(groq_api_key="x", gemini_api_key="y", enabled_providers=("gemini",)))
    assert set(only.providers) == {"gemini"}
    empty = build_provider(Settings(llm_provider="groq", enabled_providers=("groq",)))
    assert isinstance(empty, ProviderPool) and not empty.get_provider_status().available


@pytest.mark.parametrize("kw,needle", [
    (dict(acknowledged=False), "privacy"), (dict(company=""), "Company name"), (dict(profile_text=""), "CV / LinkedIn"),
    (dict(job_text=""), "Job description"), (dict(job_mode=JOB_URL, job_url=""), "URL"),
    (dict(profile_text="https://linkedin.com/in/me"), "cannot be read"), (dict(job_text="x" * 13000), "too long"),
    (dict(linkedin_url="https://example.com/me"), "LinkedIn"), (dict(company="C" * 200), "too long"),
])
def test_validation_messages(ctx, kw, needle):
    with pytest.raises(UserFacingError) as e:
        run_full(ctx, form(**kw), "c1")
    assert needle.lower() in e.value.message.lower()


def test_validation_does_not_consume_rate_limit(ctx):
    for _ in range(10):
        with pytest.raises(UserFacingError):
            run_full(ctx, form(company=""), "c1")
    assert run_full(ctx, form(), "c1").report


def test_access_code_enforced():
    c = AppContext(Settings(app_access_code="s3cret"), MockProvider())
    with pytest.raises(UserFacingError):
        run_full(c, form(access_code="nope"), "c")
    assert run_full(c, form(access_code="s3cret"), "c")


def test_full_run_and_models_used(ctx):
    res = run_full(ctx, form(linkedin_url="https://www.linkedin.com/in/amira"), "c1")
    assert res.bundle.cv_info["linkedin"].endswith("/in/amira") and "linkedin.com/in/amira" in res.letter_text
    assert len(res.models_used) == 2 and all(m.startswith("mock:") for m in res.models_used)
    assert "Northwind Energy" in res.letter_text and res.is_mock


def test_rate_limit_and_credit_release():
    c = AppContext(Settings(rate_limit_per_client=2), MockProvider())
    run_full(c, form(), "ip1"); run_full(c, form(), "ip1")
    with pytest.raises(UserFacingError) as e:
        run_full(c, form(), "ip1")
    assert "limit" in e.value.message.lower()
    run_full(c, form(), "ip2")  # other client unaffected
    # missing job title does not burn the user's quota
    c2 = AppContext(Settings(rate_limit_per_client=1), MockProvider())
    no_title = form(job_text="We need a friendly person.\nRequirements:\n- Python experience and Git skills here please", profile_text=SAMPLES["software"][1])
    with pytest.raises(UserFacingError) as e:
        run_full(c2, no_title, "ip")
    assert "job title" in e.value.message.lower()
    assert run_full(c2, no_title.__class__(**{**no_title.__dict__, "title": "Developer"}), "ip").bundle.job_title == "Developer"


def test_provider_failure_message_is_friendly():
    c = AppContext(Settings(), MockProvider(fail_with=RateLimited()))
    with pytest.raises(UserFacingError) as e:
        run_full(c, form(), "c")
    assert "rate-limited" in e.value.message and "Traceback" not in e.value.message


def test_unexpected_error_is_hidden():
    c = AppContext(Settings(), MockProvider(fail_with=RuntimeError("SECRET internal detail /home/x")))
    with pytest.raises(UserFacingError) as e:
        run_full(c, form(), "c")
    assert "SECRET" not in e.value.message


def test_regenerate_uses_cached_analysis_one_call():
    prov = MockProvider()
    c = AppContext(Settings(), prov)
    res = run_full(c, form(), "c")
    before = len(prov.calls)
    text, warns, used = regenerate_letter(c, res.bundle, "__auto__", "c")
    assert len(prov.calls) == before + 1 and "Dear Hiring Manager" in text and len(used) == 1


def test_pool_end_to_end_with_json_from_fake_http(monkeypatch):
    """Whole pipeline through ProviderPool + real Groq adapter code with stubbed HTTP."""
    import json
    from providers.groq_provider import GroqProvider
    s = Settings(groq_api_key="k")
    mock = MockProvider()
    pool = ProviderPool([GroqProvider(s)], s)
    def post(url, headers=None, json=None, timeout=None):
        class R:
            status_code, headers_ = 200, {}
            headers = {"x-ratelimit-remaining-tokens": "9000", "x-ratelimit-reset-tokens": "5s"}
            def json(self_inner):
                out = mock.generate(json_messages["m"], "x", 10).text
                return {"choices": [{"message": {"content": out}}], "model": "llama-3.3-70b-versatile", "usage": {"total_tokens": 1500}}
        json_messages["m"] = json["messages"]
        return R()
    json_messages = {}
    monkeypatch.setattr(pool.providers["groq"]._session, "post", post)
    c = AppContext(s, pool)
    res = run_full(c, form(), "c")
    assert res.models_used and all(m.startswith("groq:") for m in res.models_used)
    assert res.report.groups["matched_high"] or res.report.groups["underrepresented"]
