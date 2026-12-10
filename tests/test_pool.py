import random

import pytest

from config import Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ModelUnavailable, ProviderStatus,
    ProviderUnavailable, RateLimited, RequestTooLarge,
)
from providers.provider_pool import QuotaScope, Limits, ProviderPool, estimate_tokens


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class Fake(LLMProvider):
    def __init__(self, name, models=("m1",), script=None, usage=None, rate_info=None):
        self.name, self.display_name = name, f"{name.title()} (fake)"
        self.models, self.script, self.calls = list(models), list(script or []), []
        self.usage, self.rate_info = usage, rate_info or {}
    @property
    def auto_model_id(self): return self.models[0]
    def is_model_allowed(self, m): return m in self.models
    def list_available_models(self): return [ModelInfo(m, m, self.name) for m in self.models]
    def get_provider_status(self): return ProviderStatus(self.name, True, "live", "ok")
    def check_connection(self): return self.get_provider_status()
    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None):
        self.calls.append(model)
        step = self.script.pop(0) if self.script else None
        if isinstance(step, Exception):
            raise step
        return LLMResponse(f"from {self.name}", model, self.name, self.usage or {}, self.rate_info)


MSG = [{"role": "user", "content": "hi"}]


ROOMY = Settings(gemini_rpm=1000, openrouter_rpm=1000, openrouter_rpd=100000)


class FirstRng(random.Random):
    """Deterministic 'random' order: the named provider (if present) is always shuffled to the front."""
    def __init__(self, first): super().__init__(0); self.first = first
    def shuffle(self, lst):
        if lst and hasattr(lst[0], "name"):
            lst.sort(key=lambda p: 0 if p.name == self.first else 1)


def pool(*providers, seed=1, clock=None, rng=None, **kw):
    return ProviderPool(list(providers), ROOMY, rng=rng or random.Random(seed), clock=clock or Clock(), **kw)


def test_random_order_uses_every_provider_over_many_calls():
    a, b, c = Fake("openrouter"), Fake("groq"), Fake("gemini")
    p = pool(a, b, c, seed=7)
    firsts = {p.generate(MSG, "auto", 100).provider for _ in range(40)}
    assert firsts == {"openrouter", "groq", "gemini"}


def test_order_is_reproducible_with_seed_and_actually_shuffled():
    orders = []
    for seed in (1, 2, 3, 4, 5, 6):
        p = pool(Fake("openrouter"), Fake("groq"), Fake("gemini"), seed=seed)
        p._candidates("auto")
        orders.append(tuple(x[0].name for x in p._candidates("auto")))
    assert len(set(orders)) > 1


def test_failover_on_429_then_success_and_cooldown_skips_provider():
    clock = Clock()
    a = Fake("groq", script=[RateLimited(retry_after=30)])
    b = Fake("gemini")
    p = pool(a, b, clock=clock, rng=FirstRng("groq"))
    r = p.generate(MSG, "auto", 100)
    assert r.provider == "gemini" and a.calls == ["m1"]
    # groq is cooling down: never tried again while the cooldown lasts
    for _ in range(5):
        assert p.generate(MSG, "auto", 100).provider == "gemini"
    assert a.calls == ["m1"]
    clock.t += 31  # cooldown over: groq (always first with FirstRng) serves again
    assert p.generate(MSG, "auto", 100).provider == "groq"


def test_all_providers_limited_gives_friendly_error():
    p = pool(Fake("groq", script=[RateLimited(retry_after=120)]), Fake("gemini", script=[RateLimited(retry_after=90)]))
    with pytest.raises(RateLimited) as e:
        p.generate(MSG, "auto", 100)
    assert "try again in about" in e.value.user_message and e.value.retry_after == 90
    with pytest.raises(RateLimited):  # second call: everything blocked by cooldown, no upstream calls
        p.generate(MSG, "auto", 100)


def test_token_budget_skips_provider_that_cannot_fit_request():
    clock = Clock()
    groq = Fake("groq", models=("llama-3.3-70b-versatile",), usage={"total_tokens": 9000})
    gem = Fake("gemini")
    p = pool(groq, gem, clock=clock, rng=FirstRng("groq"))
    big = [{"role": "user", "content": "x" * 30000}]  # ~8.6k est + output tokens > 12k TPM * 0.9
    for _ in range(10):
        assert p.generate(big, "auto", 3000).provider == "gemini"
    assert groq.calls == []
    # a small request is allowed on groq, and then consumes its minute budget
    got = {p.generate(MSG, "groq::llama-3.3-70b-versatile", 100).provider}
    assert got == {"groq"}
    p.generate(MSG, "groq::llama-3.3-70b-versatile", 100)  # 9000 + est <= 10800, still ok
    with pytest.raises(RateLimited):  # third would exceed the 12K TPM budget -> skipped locally, no upstream call
        n = len(groq.calls)
        try:
            p.generate(MSG, "groq::llama-3.3-70b-versatile", 2500)
        finally:
            assert len(groq.calls) == n
    clock.t += 61
    assert p.generate(MSG, "groq::llama-3.3-70b-versatile", 100).provider == "groq"


def test_live_rate_headers_block_when_tokens_remaining_too_low():
    groq = Fake("groq", models=("llama-3.1-8b-instant",), rate_info={"remaining_tokens": 50, "reset_seconds": 20})
    p = pool(groq)
    p.generate(MSG, "auto", 100)
    with pytest.raises(RateLimited):
        p.generate(MSG, "auto", 500)  # needs ~500 tokens but only 50 remain for 20s
    assert len(groq.calls) == 1


def test_daily_request_limit_openrouter():
    s = Settings(openrouter_rpd=2, openrouter_rpm=100)
    p = ProviderPool([Fake("openrouter", models=("openrouter/free",))], s, rng=random.Random(1), clock=Clock())
    p.generate(MSG, "auto", 10)
    p.generate(MSG, "auto", 10)  # one recorded call = 1 < 1.8 (90% of 2), so a second is still allowed
    # two recorded calls >= 1.8, so the third is blocked locally with no upstream request
    with pytest.raises(RateLimited):
        p.generate(MSG, "auto", 10)


def test_model_unavailable_tries_next_model_of_same_provider():
    g = Fake("gemini", models=("new-model", "old-model"), script=[ModelUnavailable()])
    p = pool(g)
    r = p.generate(MSG, "auto", 100)
    assert r.provider == "gemini" and len(g.calls) == 2 and g.calls[0] != g.calls[1]
    # the unavailable model is remembered and not retried
    for _ in range(4):
        p.generate(MSG, "auto", 100)
    assert g.calls.count(g.calls[0]) == 1


def test_invalid_key_disables_provider_and_others_serve():
    bad = Fake("groq", script=[InvalidApiKey()])
    p = pool(bad, Fake("gemini"), rng=FirstRng("groq"))
    outs = {p.generate(MSG, "auto", 10).provider for _ in range(10)}
    assert outs == {"gemini"} and len(bad.calls) <= 1


def test_only_invalid_keys_reports_key_problem():
    p = pool(Fake("groq", script=[InvalidApiKey()]))
    with pytest.raises(InvalidApiKey):
        p.generate(MSG, "auto", 10)


def test_outage_and_bad_json_responses_fail_over():
    p = pool(Fake("groq", script=[ProviderUnavailable()]), Fake("gemini", script=[InvalidModelResponse()]),
             Fake("openrouter"), seed=5)
    assert p.generate(MSG, "auto", 10).provider == "openrouter"


def test_request_too_large_marks_model_and_skips_next_time():
    small = Fake("groq", models=("llama-3.1-8b-instant",), script=[RequestTooLarge()])
    p = pool(small, Fake("gemini"), rng=FirstRng("groq"))
    p.generate(MSG, "auto", 4000)
    big_calls = len(small.calls)
    for _ in range(5):
        p.generate(MSG, "auto", 4000)
    assert len(small.calls) == big_calls  # not retried at this size


def test_attempts_are_bounded():
    ps = [Fake(n, models=("a", "b", "c"), script=[ProviderUnavailable()] * 3) for n in ("groq", "gemini", "openrouter")]
    p = pool(*ps, max_attempts=4)
    with pytest.raises(ProviderUnavailable):
        p.generate(MSG, "auto", 10)
    assert sum(len(x.calls) for x in ps) == 4


def test_explicit_selection_uses_only_that_provider_and_validates():
    a, b = Fake("groq", models=("m1", "m2")), Fake("gemini")
    p = pool(a, b)
    assert p.generate(MSG, "groq::m2", 10).model == "m2" and not b.calls
    with pytest.raises(ModelUnavailable):
        p.generate(MSG, "groq::not-enabled", 10)
    with pytest.raises(ModelUnavailable):
        p.generate(MSG, "openai/gpt-4o", 10)
    assert not p.is_model_allowed("openrouter::paid/model") and p.is_model_allowed("auto")


def test_listing_labels_and_status():
    p = pool(Fake("groq"), Fake("gemini"))
    ids = [m.id for m in p.list_available_models()]
    assert ids == ["groq::m1", "gemini::m1"]
    assert "Groq" in p.auto_label and p.get_provider_status().available
    assert not ProviderPool([], Settings()).get_provider_status().available
    with pytest.raises(InvalidApiKey):
        ProviderPool([], Settings()).generate(MSG, "auto", 10)


def test_quota_scope_windows():
    sc = QuotaScope(Limits(rpm=10, tpm=1000))
    assert sc.wait_seconds(100, 0) == 0
    for i in range(9):
        sc.record(10, i)
    assert sc.wait_seconds(10, 9) > 0           # 9 requests >= 90% of 10 rpm
    assert sc.wait_seconds(10, 100) == 0        # window passed
    assert sc.wait_seconds(5000, 100) == float("inf")  # can never fit in the TPM budget
    assert estimate_tokens([{"content": "a" * 350}], 100) == 200
