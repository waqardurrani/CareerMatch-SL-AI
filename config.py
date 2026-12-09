"""Central configuration, loaded once at start-up from environment variables.

Secrets are only ever read from the environment and are never logged or
rendered in the UI.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "prompts"
DATA_DIR = BASE_DIR / "data"

# Free routers explicitly documented by OpenRouter. Anything else must end in ":free".
ALLOWED_FREE_ROUTERS = frozenset({"openrouter/free"})


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "auto"
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_auto_model: str = "openrouter/free"
    openrouter_fallback_models: tuple[str, ...] = ()
    openrouter_app_url: str = ""
    openrouter_app_title: str = "CareerMatch AI"
    enable_mock_in_ui: bool = False

    max_job_chars: int = 12000
    max_cv_chars: int = 15000
    max_output_tokens: int = 2500
    llm_timeout_seconds: int = 90
    max_concurrent_analyses: int = 2
    rate_limit_per_client: int = 3
    rate_limit_window_seconds: int = 600
    global_rate_limit_per_hour: int = 40

    weight_exact: float = 0.40
    weight_synonym: float = 0.25
    weight_context: float = 0.35

    app_access_code: str = field(default="", repr=False)
    port: int = 7860
    log_level: str = "INFO"

    fetch_timeout_seconds: int = 10
    fetch_max_bytes: int = 1_000_000
    fetch_max_redirects: int = 3
    temp_file_ttl_seconds: int = 900

    @property
    def has_api_key(self) -> bool:
        return bool(self.openrouter_api_key)

    @property
    def normalised_weights(self) -> tuple[float, float, float]:
        w = (max(self.weight_exact, 0), max(self.weight_synonym, 0), max(self.weight_context, 0))
        total = sum(w) or 1.0
        return (w[0] / total, w[1] / total, w[2] / total)


def load_settings() -> Settings:
    fallback = tuple(
        m.strip() for m in os.getenv("OPENROUTER_FALLBACK_FREE_MODELS", "").split(",") if m.strip()
    )
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto",
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_auto_model=os.getenv("OPENROUTER_AUTO_FREE_MODEL", "openrouter/free").strip(),
        openrouter_fallback_models=fallback,
        openrouter_app_url=os.getenv("OPENROUTER_APP_URL", "").strip(),
        openrouter_app_title=os.getenv("OPENROUTER_APP_TITLE", "CareerMatch AI").strip(),
        enable_mock_in_ui=_bool("ENABLE_MOCK_IN_UI", False),
        max_job_chars=_int("MAX_JOB_CHARS", 12000),
        max_cv_chars=_int("MAX_CV_CHARS", 15000),
        max_output_tokens=_int("MAX_OUTPUT_TOKENS", 2500),
        llm_timeout_seconds=_int("LLM_TIMEOUT_SECONDS", 90),
        max_concurrent_analyses=max(1, _int("MAX_CONCURRENT_ANALYSES", 2)),
        rate_limit_per_client=_int("RATE_LIMIT_PER_CLIENT", 3),
        rate_limit_window_seconds=_int("RATE_LIMIT_WINDOW_SECONDS", 600),
        global_rate_limit_per_hour=_int("GLOBAL_RATE_LIMIT_PER_HOUR", 40),
        weight_exact=_float("WEIGHT_EXACT", 0.40),
        weight_synonym=_float("WEIGHT_SYNONYM", 0.25),
        weight_context=_float("WEIGHT_CONTEXT", 0.35),
        app_access_code=os.getenv("APP_ACCESS_CODE", "").strip(),
        port=_int("PORT", 7860),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
