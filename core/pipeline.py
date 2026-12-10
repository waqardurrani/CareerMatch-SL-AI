"""Framework-independent application workflow (used by the Streamlit UI and by tests)."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Callable

from config import Settings
from core.analysis_engine import (
    TASK_BOTH, TASK_LETTER, AnalysisBundle, AnalysisEngine, MissingJobTitle,
)
from core.output_validator import InvalidAIResponse
from generators import keyword_generator as kg
from generators.cover_letter_generator import build_letter_text
from providers.base_provider import LLMProvider, ProviderError
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.mock_provider import MOCK_MODEL_ID, MockProvider
from providers.model_registry import AUTO_VALUE, ModelRegistry
from providers.openrouter_provider import OpenRouterProvider
from providers.provider_pool import ProviderPool
from security import input_validation as iv
from security.rate_limiter import RateLimitExceeded, RateLimiter

log = logging.getLogger("careermatch.pipeline")
MOCK_VALUE = "__mock__"
JOB_PASTE, JOB_URL = "Paste Job Description", "Job Advertisement URL"
PROF_CV, PROF_LI = "CV Text", "LinkedIn Profile Text"


class UserFacingError(Exception):
    """Message is safe to show to the user."""
    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.message, self.kind = message, kind


@dataclass
class FormInput:
    job_mode: str = JOB_PASTE
    job_text: str = ""
    job_url: str = ""
    profile_mode: str = PROF_CV
    profile_text: str = ""
    linkedin_url: str = ""
    company: str = ""
    title: str = ""
    model_sel: str = AUTO_VALUE
    acknowledged: bool = False
    access_code: str = ""


@dataclass
class PipelineResult:
    bundle: AnalysisBundle
    report: kg.ReportData
    letter_text: str
    warnings: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    label: str = ""
    is_mock: bool = False


def build_provider(s: Settings) -> LLMProvider:
    """Mock when no key is configured (or LLM_PROVIDER=mock); otherwise a quota-aware pool of free providers."""
    if s.llm_provider == "mock":
        return MockProvider()
    configured = s.configured_providers
    if not configured and s.llm_provider == "auto":
        return MockProvider()
    classes = {"openrouter": OpenRouterProvider, "groq": GroqProvider, "gemini": GeminiProvider}
    return ProviderPool([classes[n](s) for n in configured], s)


class AppContext:
    """Process-wide singletons (provider pool, quota state, rate limiter)."""

    def __init__(self, settings: Settings, provider: LLMProvider | None = None):
        self.s = settings
        self.provider = provider or build_provider(settings)
        self.registry = ModelRegistry(self.provider, settings)
        self.mock = self.provider if isinstance(self.provider, MockProvider) else (
            MockProvider() if settings.enable_mock_in_ui else None)
        self.engine = AnalysisEngine(settings, self.provider)
        self.mock_engine = AnalysisEngine(settings, self.mock) if self.mock else None
        self.limiter = RateLimiter(settings.rate_limit_per_client, settings.rate_limit_window_seconds,
                                   settings.global_rate_limit_per_hour, settings.max_concurrent_analyses)

    @property
    def is_mock(self) -> bool:
        return isinstance(self.provider, MockProvider)

    def pick(self, selection: str | None) -> tuple[AnalysisEngine, str, str, bool]:
        """Return (engine, model_id, human label, is_mock)."""
        if selection == MOCK_VALUE and self.mock_engine:
            return self.mock_engine, MOCK_MODEL_ID, "Mock model via Mock provider", True
        return self.engine, self.registry.resolve(selection), self.registry.describe(selection), self.is_mock

    def choices(self) -> list[tuple[str, str]]:
        ch = self.registry.choices()
        if self.mock and not self.is_mock:
            ch.append(("Mock provider (offline demo, not AI)", MOCK_VALUE))
        return ch


# ----------------------------------------------------------------------------- validation
def validate_form(ctx: AppContext, f: FormInput) -> tuple[str, str, str]:
    """Return (job_text, profile_text, linkedin_url) or raise UserFacingError. Never mutates the form."""
    s = ctx.s
    if not iv.check_access_code(f.access_code, s.app_access_code):
        raise UserFacingError("Invalid access code.")
    if not f.acknowledged:
        raise UserFacingError("Please read the privacy notice and tick the acknowledgement box before continuing.")
    company, profile = iv.sanitize_text(f.company), iv.sanitize_text(f.profile_text)
    job = iv.sanitize_text(f.job_text) if f.job_mode == JOB_PASTE else ""
    missing = []
    if not company:
        missing.append("Company name")
    if not profile:
        missing.append("CV / LinkedIn profile text")
    if f.job_mode == JOB_PASTE and not job:
        missing.append("Job description")
    if f.job_mode == JOB_URL and not (f.job_url or "").strip():
        missing.append("Job advertisement URL")
    if missing:
        raise UserFacingError("Please complete the required field(s): " + ", ".join(missing) + ". Your input has been kept.")
    if len(company) > 120:
        raise UserFacingError("Company name is too long (maximum 120 characters).")
    if iv.looks_like_only_url(profile):
        raise UserFacingError("A profile link on its own cannot be read. Please paste your CV or LinkedIn profile text. "
                              "Links are never visited.")
    li = (f.linkedin_url or "").strip()
    if li and (not iv.is_linkedin_url(li) or "/in/" not in li):
        raise UserFacingError("The LinkedIn profile URL does not look like a LinkedIn profile link. Leave it empty or correct it.")
    try:
        if f.job_mode == JOB_URL:
            job = iv.fetch_job_page(f.job_url, s.fetch_timeout_seconds, s.fetch_max_bytes, s.fetch_max_redirects)
        iv.validate_length(job, s.max_job_chars, "The job description", 80)
        iv.validate_length(profile, s.max_cv_chars, "The CV text", 80)
    except iv.ValidationError as e:
        raise UserFacingError(str(e)) from None
    return job, profile, li


def _provider_error_message(exc: Exception) -> str:
    if isinstance(exc, ProviderError):
        return exc.user_message
    if isinstance(exc, InvalidAIResponse):
        return ("The AI model returned a response that could not be validated, even after one correction attempt. "
                "Please try again or choose another model.")
    return "An unexpected error occurred. Please try again."


# ----------------------------------------------------------------------------- workflows
def run_full(ctx: AppContext, f: FormInput, client_id: str, progress: Callable[[str], None] | None = None) -> PipelineResult:
    job, profile, li = validate_form(ctx, f)
    try:
        ctx.limiter.check(client_id)
    except RateLimitExceeded as e:
        raise UserFacingError(str(e)) from None
    engine, model, label, is_mock = ctx.pick(f.model_sel)
    if not ctx.limiter.acquire_slot():
        ctx.limiter.release_credit(client_id)
        raise UserFacingError("The service is busy with other requests. Please try again in a minute.")
    try:
        company = iv.sanitize_text(f.company)
        bundle = engine.analyse(job, profile, company, f.title or "", model, progress=progress, model_label=label)
        if li:
            bundle.cv_info["linkedin"] = li
        out = engine.generate(bundle, model, TASK_BOTH, progress=progress)
    except MissingJobTitle:
        ctx.limiter.release_credit(client_id)
        raise UserFacingError("We could not identify the job title in the advertisement. Please type it into the "
                              "optional 'Job title' field and run again.") from None
    except (ProviderError, InvalidAIResponse) as e:
        raise UserFacingError(_provider_error_message(e)) from None
    except Exception as e:  # noqa: BLE001 - never leak internals or user text
        log.error("Analysis failure: %s", type(e).__name__)
        raise UserFacingError("An unexpected error occurred. Please try again.") from None
    finally:
        ctx.limiter.release_slot()
    warns = list(out.warnings)
    if not bundle.cv_info.get("name"):
        warns.append("Your name could not be detected in the CV; replace [Your Name] in the letter.")
    if bundle.title_source == "manual":
        warns.append("The job title was not found in the advertisement, so the title you entered was used.")
    report = kg.ReportData(bundle.job_title, company, bundle.relevance, kg.group(out.result.recommendations), label, is_mock)
    letter = build_letter_text(bundle.cv_info, company, bundle.job_title, out.result.cover_letter.subject_line,
                               out.result.cover_letter.paragraphs)
    return PipelineResult(bundle, report, letter, warns, bundle.models_used + out.models_used, label, is_mock)


def regenerate_letter(ctx: AppContext, bundle: AnalysisBundle, selection: str, client_id: str) -> tuple[str, list[str], list[str]]:
    """One LLM request, reusing the session's analysis. Returns (letter_text, warnings, models_used)."""
    try:
        ctx.limiter.check(client_id)
    except RateLimitExceeded as e:
        raise UserFacingError(str(e)) from None
    engine, model, _, _ = ctx.pick(selection)
    if not ctx.limiter.acquire_slot():
        ctx.limiter.release_credit(client_id)
        raise UserFacingError("The service is busy. Please try again shortly.")
    try:
        out = engine.generate(bundle, model, TASK_LETTER)
    except (ProviderError, InvalidAIResponse) as e:
        raise UserFacingError(_provider_error_message(e)) from None
    except Exception as e:  # noqa: BLE001
        log.error("Regeneration failure: %s", type(e).__name__)
        raise UserFacingError("An unexpected error occurred. Please try again.") from None
    finally:
        ctx.limiter.release_slot()
    text = build_letter_text(bundle.cv_info, bundle.company, bundle.job_title, out.result.cover_letter.subject_line,
                             out.result.cover_letter.paragraphs)
    return text, out.warnings, out.models_used
