"""Dynamic registry of selectable models. Never hard-codes a permanent free-model list."""
from __future__ import annotations

import logging
import threading
import time

from config import Settings
from providers.base_provider import LLMProvider, ModelInfo, ProviderError
from providers.openrouter_provider import is_free_model_id

log = logging.getLogger("careermatch.registry")
AUTO_VALUE = "__auto__"


class ModelRegistry:
    def __init__(self, provider: LLMProvider, settings: Settings, ttl_seconds: int = 900):
        self.provider, self.settings, self.ttl = provider, settings, ttl_seconds
        self._cache: list[ModelInfo] = []
        self._fetched = 0.0
        self._catalog_ok = True
        self._lock = threading.Lock()

    def _auto_id(self) -> str:
        if self.provider.name == "mock":
            return self.provider.list_available_models()[0].id
        return self.settings.openrouter_auto_model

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
                         if self.provider.name != "openrouter" or is_free_model_id(m)]
            self._cache, self._fetched = found, time.time()
            return list(found)

    def choices(self) -> list[tuple[str, str]]:
        """(label, value) pairs for the UI dropdown."""
        out = [(f"Automatic Free Model ({self._auto_id()})", AUTO_VALUE)]
        for m in self.models():
            if m.id == self._auto_id():
                continue
            out.append((f"{m.name} - {self.provider.display_name.split(' (')[0]}", m.id))
        return out

    def resolve(self, selection: str | None) -> str:
        """Return a concrete, allowed model id. Never returns a non-free id."""
        if not selection or selection == AUTO_VALUE:
            return self._auto_id()
        if not self.provider.is_model_allowed(selection):
            return self._auto_id()
        return selection

    def describe(self, selection: str | None) -> str:
        mid = self.resolve(selection)
        return f"{mid} via {self.provider.display_name}"

    @property
    def catalog_ok(self) -> bool:
        return self._catalog_ok
