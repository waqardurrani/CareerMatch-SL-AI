"""Quota-aware multi-provider router.

For every LLM request the pool:
  1. estimates the tokens needed (prompt + max output),
  2. drops providers/models that are cooling down, have exhausted their local request/token budget,
     or are known to be too small for this request,
  3. tries the rest in RANDOM order (providers shuffled, then each provider's models shuffled),
  4. fails over on 429 / outage / bad key / missing model, recording cooldowns and live rate-limit headers,
  5. gives up after a small fixed number of upstream attempts (never loops indefinitely).

State is in memory only. Free-tier numbers are defaults and are corrected at run time by HTTP 429s and
(for Groq) x-ratelimit-* response headers.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass

from config import Settings
from providers.base_provider import (
    InvalidApiKey, InvalidModelResponse, LLMProvider, LLMResponse, ModelInfo, ModelUnavailable, ProviderError,
    ProviderStatus, ProviderUnavailable, RateLimited, RequestTooLarge,
)

log = logging.getLogger("careermatch.pool")
SEP = "::"
AUTO = "auto"
SAFETY = 0.9  # use at most 90% of any published limit


@dataclass(frozen=True)
class Limits:
    rpm: int = 0
    rpd: int = 0
    tpm: int = 0
    tpd: int = 0  # 0 = not enforced locally


# Published Groq free-plan numbers (per model, per organisation). Anything unknown is left to 429/headers.
GROQ_LIMITS = {
    "llama-3.3-70b-versatile": Limits(rpm=30, rpd=1000, tpm=12000, tpd=100000),
    "llama-3.1-8b-instant": Limits(rpm=30, rpd=14400),
    "openai/gpt-oss-120b": Limits(rpm=30, rpd=1000),
    "openai/gpt-oss-20b": Limits(rpm=30, rpd=1000),
}


def estimate_tokens(messages: list[dict], max_output: int) -> int:
    chars = sum(len(m.get("content", "")) for m in messages)
    return int(chars / 3.5) + max_output


class QuotaScope:
    """Sliding-window usage + cooldown tracking for one provider or one model."""

    def __init__(self, limits: Limits | None = None):
        self.limits = limits or Limits()
        self.events: deque[tuple[float, int]] = deque()
        self.cooldown_until = 0.0
        self.too_large_at = float("inf")
        self._remaining: tuple[int, float] | None = None  # (tokens, valid_until)

    def _prune(self, now: float) -> None:
        while self.events and now - self.events[0][0] > 86400:
            self.events.popleft()

    def _window(self, now: float, seconds: int) -> tuple[int, int]:
        reqs = toks = 0
        for t, n in self.events:
            if now - t <= seconds:
                reqs += 1
                toks += n
        return reqs, toks

    def wait_seconds(self, est: int, now: float) -> float:
        """0 when usable now, otherwise an approximate wait (inf if the request can never fit)."""
        self._prune(now)
        waits = [max(0.0, self.cooldown_until - now)]
        lim = self.limits
        if est >= self.too_large_at:
            return float("inf")
        if lim.tpm and est > lim.tpm * SAFETY:
            return float("inf")
        if self._remaining and now < self._remaining[1] and est > self._remaining[0]:
            waits.append(self._remaining[1] - now)
        r60, t60 = self._window(now, 60)
        if lim.rpm and r60 >= lim.rpm * SAFETY:
            waits.append(60 - (now - next(t for t, _ in self.events if now - t <= 60)))
        if lim.tpm and t60 + est > lim.tpm * SAFETY:
            waits.append(60 - (now - next(t for t, _ in self.events if now - t <= 60)) if self.events else 60)
        r24, t24 = self._window(now, 86400)
        if lim.rpd and r24 >= lim.rpd * SAFETY:
            waits.append(86400 - (now - self.events[0][0]))
        if lim.tpd and t24 + est > lim.tpd * SAFETY:
            waits.append(86400 - (now - self.events[0][0]) if self.events else 86400)
        return max(waits)

    def record(self, tokens: int, now: float) -> None:
        self.events.append((now, max(0, int(tokens))))

    def cooldown(self, seconds: float, now: float) -> None:
        self.cooldown_until = max(self.cooldown_until, now + max(1.0, seconds))

    def note_too_large(self, est: int) -> None:
        self.too_large_at = min(self.too_large_at, est)

    def note_remaining(self, tokens: int, reset_seconds: float | None, now: float) -> None:
        self._remaining = (tokens, now + (reset_seconds if reset_seconds is not None else 60))


class ProviderPool(LLMProvider):
    name = "pool"
    display_name = "Multi-provider free pool"

    def __init__(self, providers: list[LLMProvider], settings: Settings,
                 rng: random.Random | None = None, clock=time.monotonic, max_attempts: int = 4):
        self.providers = {p.name: p for p in providers}
        self.s = settings
        self.rng = rng or random.Random()
        self.clock = clock
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self._scopes: dict[str, QuotaScope] = {}
        self.last_route: list[str] = []  # provider names tried by the most recent call (diagnostics only)

    # ---------------------------------------------------------------- scopes / limits
    def _scope(self, key: str, limits: Limits | None = None) -> QuotaScope:
        with self._lock:
            if key not in self._scopes:
                self._scopes[key] = QuotaScope(limits)
            return self._scopes[key]

    def _provider_scope(self, pname: str) -> QuotaScope:
        lim = Limits()
        if pname == "openrouter":
            lim = Limits(rpm=self.s.openrouter_rpm, rpd=self.s.openrouter_rpd)
        return self._scope(f"p:{pname}", lim)

    def _model_scope(self, pname: str, model: str) -> QuotaScope:
        lim = Limits()
        if pname == "groq":
            lim = GROQ_LIMITS.get(model, Limits(rpm=30))
        elif pname == "gemini":
            lim = Limits(rpm=self.s.gemini_rpm, rpd=self.s.gemini_rpd)
        return self._scope(f"m:{pname}{SEP}{model}", lim)

    def _routing_models(self, provider: LLMProvider) -> list[str]:
        if provider.name == "openrouter":
            return [provider.auto_model_id]
        return [m.id for m in provider.list_available_models()]

    def _rate_scope(self, pname: str, model: str) -> QuotaScope:
        # OpenRouter's free quota is account-wide; Groq/Gemini quotas are per model.
        return self._provider_scope(pname) if pname == "openrouter" else self._model_scope(pname, model)

    # ---------------------------------------------------------------- LLMProvider interface
    @property
    def auto_model_id(self) -> str:
        return AUTO

    @property
    def auto_label(self) -> str:
        names = ", ".join(self.providers[p].display_name.split(" (")[0] for p in self.providers)
        return f"Automatic - random provider with free quota left ({names})"

    def describe_model(self, model_id: str) -> str:
        if model_id == AUTO:
            return self.auto_label
        pname, _, m = model_id.partition(SEP)
        prov = self.providers.get(pname)
        return f"{m} via {prov.display_name if prov else pname}"

    def model_choice_label(self, info: ModelInfo) -> str:
        prov = self.providers.get(info.provider)
        return f"{info.name} - {prov.display_name.split(' (')[0] if prov else info.provider}"

    def list_available_models(self) -> list[ModelInfo]:
        out: list[ModelInfo] = []
        for pname, prov in self.providers.items():
            try:
                models = prov.list_available_models()
            except ProviderError:
                models = [ModelInfo(prov.auto_model_id, prov.auto_model_id, pname, True)]
            for m in models[:15]:
                out.append(ModelInfo(f"{pname}{SEP}{m.id}", m.name, pname, True, m.context_length))
        return out

    def is_model_allowed(self, model: str) -> bool:
        if model == AUTO:
            return True
        pname, sep, m = model.partition(SEP)
        prov = self.providers.get(pname)
        return bool(sep and prov and prov.is_model_allowed(m))

    def get_provider_status(self) -> ProviderStatus:
        if not self.providers:
            return ProviderStatus(self.name, False, "live", "No AI provider API keys are configured.")
        names = ", ".join(p.display_name.split(" (")[0] for p in self.providers.values())
        return ProviderStatus(self.name, True, "live", f"Free providers configured: {names}.")

    def check_connection(self) -> ProviderStatus:
        return self.get_provider_status()

    def quota_snapshot(self) -> dict[str, float]:
        """Seconds each provider/model must wait for a typical request (diagnostics; no secrets)."""
        now = self.clock()
        return {k: round(v.wait_seconds(0, now), 1) for k, v in self._scopes.items()}

    # ---------------------------------------------------------------- routing
    def _candidates(self, model: str) -> list[tuple[LLMProvider, list[str]]]:
        if model and model != AUTO:
            pname, sep, m = model.partition(SEP)
            prov = self.providers.get(pname)
            if not (sep and prov and prov.is_model_allowed(m)):
                raise ModelUnavailable()
            return [(prov, [m])]
        order = list(self.providers.values())
        self.rng.shuffle(order)
        result = []
        for prov in order:
            models = self._routing_models(prov)
            self.rng.shuffle(models)
            result.append((prov, models))
        return result

    def generate(self, messages, model, max_tokens, temperature=0.3, timeout=None) -> LLMResponse:
        if not self.providers:
            raise InvalidApiKey("No AI provider API keys are configured.")
        est = estimate_tokens(messages, max_tokens)
        attempts, waits = 0, []
        saw = {"rate": False, "key": False, "other": False, "blocked": False}
        self.last_route = []
        for prov, models in self._candidates(model):
            pname = prov.name
            for m in models:
                if attempts >= self.max_attempts:
                    break
                now = self.clock()
                w = max(self._provider_scope(pname).wait_seconds(est, now), self._model_scope(pname, m).wait_seconds(est, now))
                if w > 0:
                    saw["blocked"] = True
                    if w != float("inf"):
                        waits.append(w)
                    continue
                attempts += 1
                self.last_route.append(f"{pname}{SEP}{m}")
                try:
                    resp = prov.generate(messages, m, max_tokens, temperature, timeout)
                except RateLimited as e:
                    saw["rate"] = True
                    secs = e.retry_after if e.retry_after else (10800 if e.daily else self.s.default_cooldown_seconds)
                    self._rate_scope(pname, m).cooldown(secs, self.clock())
                    waits.append(secs)
                    log.info("%s rate-limited (cooldown %.0fs)", pname, secs)
                    continue
                except InvalidApiKey:
                    saw["key"] = True
                    self._provider_scope(pname).cooldown(3600, self.clock())
                    log.warning("%s rejected its API key", pname)
                    break
                except ModelUnavailable:
                    saw["other"] = True
                    self._model_scope(pname, m).cooldown(3600, self.clock())
                    continue
                except RequestTooLarge:
                    saw["other"] = True
                    self._model_scope(pname, m).note_too_large(est)
                    continue
                except (ProviderUnavailable, InvalidModelResponse):
                    saw["other"] = True
                    self._model_scope(pname, m).cooldown(30, self.clock())
                    continue
                self._after_success(pname, m, resp, est)
                return LLMResponse(resp.text, resp.model, pname, resp.usage, resp.rate_info)
        raise self._final_error(saw, waits)

    def _after_success(self, pname: str, m: str, resp: LLMResponse, est: int) -> None:
        now = self.clock()
        tokens = int((resp.usage or {}).get("total_tokens") or est)
        self._provider_scope(pname).record(tokens, now)
        scope = self._model_scope(pname, m)
        scope.record(tokens, now)
        info = resp.rate_info or {}
        if info.get("remaining_tokens") is not None:
            scope.note_remaining(info["remaining_tokens"], info.get("reset_seconds"), now)
        if info.get("remaining_requests") == 0:
            scope.cooldown(info.get("reset_seconds") or 60, now)

    def _final_error(self, saw: dict, waits: list[float]) -> ProviderError:
        wait = min((w for w in waits if w > 0), default=None)
        if saw["rate"] or saw["blocked"]:
            mins = max(1, int((wait or 60) // 60) + (1 if (wait or 60) % 60 else 0))
            return RateLimited(
                "All configured free AI providers are at their limits right now. "
                f"Please try again in about {mins} minute(s).", retry_after=wait)
        if saw["key"] and not saw["other"]:
            return InvalidApiKey("The configured AI provider key(s) were rejected. The site administrator needs to check them.")
        return ProviderUnavailable("None of the configured AI providers could answer right now. Please try again shortly.")
