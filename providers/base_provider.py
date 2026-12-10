"""Common LLM provider interface. Business logic only ever talks to this interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class ProviderError(Exception):
    """Base provider failure. `user_message` is always safe to display."""
    user_message = "The AI service reported a problem. Please try again."

    def __init__(self, user_message: str | None = None):
        super().__init__(user_message or self.user_message)
        if user_message:
            self.user_message = user_message


class ProviderUnavailable(ProviderError):
    user_message = "The AI model service is currently unavailable. Please try again in a few minutes."


class InvalidApiKey(ProviderError):
    user_message = "The AI provider rejected the configured API key. The site administrator needs to check it."


class RateLimited(ProviderError):
    user_message = "The free AI models are rate-limited right now (HTTP 429). Please wait a minute and try again."

    def __init__(self, user_message: str | None = None, retry_after: float | None = None, daily: bool = False):
        super().__init__(user_message)
        self.retry_after = retry_after
        self.daily = daily  # True when a per-day quota (not a per-minute one) was exhausted


class RequestTooLarge(ProviderError):
    user_message = "The request is too large for this model's free-tier token limit."


class ModelUnavailable(ProviderError):
    user_message = "The selected AI model is not available. Try 'Automatic Free Model' or another model."


class PaidModelBlocked(ProviderError):
    user_message = "Only free models are allowed. The requested model was blocked."


class InvalidModelResponse(ProviderError):
    user_message = "The AI model returned an empty or unreadable response. Please try again."


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    provider: str
    free: bool = True
    context_length: int | None = None


@dataclass(frozen=True)
class ProviderStatus:
    provider: str
    available: bool
    mode: str  # "live" | "mock"
    message: str


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    usage: dict = field(default_factory=dict)
    rate_info: dict = field(default_factory=dict)  # remaining_tokens / remaining_requests / reset_seconds when known


class LLMProvider(ABC):
    name: str = "base"
    display_name: str = "Base provider"

    @abstractmethod
    def list_available_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    def check_connection(self) -> ProviderStatus: ...

    @abstractmethod
    def generate(self, messages: list[dict], model: str, max_tokens: int,
                 temperature: float = 0.3, timeout: int | None = None) -> LLMResponse: ...

    @abstractmethod
    def get_provider_status(self) -> ProviderStatus:
        """Cheap, non-network status for display (never exposes secrets)."""

    @property
    def auto_model_id(self) -> str:
        """Model id used when the user picks 'Automatic'."""
        return "auto"

    @property
    def auto_label(self) -> str:
        return f"Automatic Free Model ({self.auto_model_id})"

    def describe_model(self, model_id: str) -> str:
        return f"{model_id} via {self.display_name}"

    def model_choice_label(self, info: "ModelInfo") -> str:
        return f"{info.name} - {self.display_name.split(' (')[0]}"

    def is_model_allowed(self, model: str) -> bool:
        return True


# ---------------------------------------------------------------------------- shared helpers
import re as _re


def parse_duration_seconds(value: str | None) -> float | None:
    """Parse '7.66s', '2m59.56s', '1h2m3s', '250ms' or a bare number of seconds."""
    if not value:
        return None
    v = value.strip().lower()
    try:
        return float(v)
    except ValueError:
        pass
    total, found = 0.0, False
    for num, unit in _re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", v):
        found = True
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total if found else None


def looks_like_daily_quota(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in ("per day", "perday", "per-day", "daily", "tokens per day", "requests per day"))


def safe_error_text(resp) -> str:
    """Provider error text for classification only; never logged or shown to users."""
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001
        return ""
    return str(body)[:600]
