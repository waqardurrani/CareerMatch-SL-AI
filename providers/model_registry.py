"""Dynamic registry of selectable models. Never hard-codes a permanent free-model list."""
from __future__ import annotations

import logging
import threading
import time

from config import Settings
from providers.base_provider import LLMProvider, ModelInfo, ProviderError

log = logging.getLogger("careermatch.registry")
AUTO_VALUE = "__auto__"


class ModelRegistry:
    def __init__(self, provider: LLMProvider, settings: Settings, ttl_seconds: int = 900):
        self.provider, self.settings, self.ttl = provider, settings, ttl_seconds
        self._cache: list[ModelInfo] = []
        self._fetched = 0.0
        self._catalog_ok = True
        self._lock = threading.Lock()

    def models(self, force: bool = False) -> list[ModelInfo]:
        with self._lock:
            if self._cache and not force and time.time() - self._fetched < self.ttl:
                return list(self._cache)
            try:
                found = self.provider.list_available_models()
                self._catalog_ok = True
            except ProviderError:
                self._catalog_ok = False
                found = [ModelInfo(m, m, self.provider.name, True) for m in self.settings.openrouter_fallback_models
                         if self.provider.is_model_allowed(m)]
            self._cache, self._fetched = found, time.time()
            return list(found)

    def choices(self) -> list[tuple[str, str]]:
        """(label, value) pairs for the UI selector."""
        out = [(self.provider.auto_label, AUTO_VALUE)]
        for m in self.models():
            if m.id == self.provider.auto_model_id:
                continue
            out.append((self.provider.model_choice_label(m), m.id))
        return out

    def resolve(self, selection: str | None) -> str:
        """Return a concrete, allowed model id (or the provider's automatic id). Never a non-free id."""
        if not selection or selection == AUTO_VALUE or not self.provider.is_model_allowed(selection):
            return self.provider.auto_model_id
        return selection

    def describe(self, selection: str | None) -> str:
        return self.provider.describe_model(self.resolve(selection))

    @property
    def catalog_ok(self) -> bool:
        return self._catalog_ok
