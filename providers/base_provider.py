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
    user_message = "The free AI model is rate-limited right now (HTTP 429). Please wait a minute and try again."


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

    def is_model_allowed(self, model: str) -> bool:
        return True
