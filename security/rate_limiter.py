"""Application-level throttling: per-client sliding window, global hourly budget,
and a global concurrency limit. State is in memory only (no persistence)."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int = 0):
        super().__init__(message)
        self.retry_after = retry_after


class RateLimiter:
    def __init__(self, per_client: int, window_seconds: int, global_per_hour: int, max_concurrent: int):
        self.per_client = per_client
        self.window = window_seconds
        self.global_per_hour = global_per_hour
        self._clients: dict[str, deque[float]] = defaultdict(deque)
        self._global: deque[float] = deque()
        self._lock = threading.Lock()
        self._sem = threading.BoundedSemaphore(max_concurrent)

    def _prune(self, dq: deque, horizon: float, now: float) -> None:
        while dq and now - dq[0] > horizon:
            dq.popleft()

    def check(self, client_id: str, now: float | None = None) -> None:
        """Record one analysis for client_id or raise RateLimitExceeded."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._prune(self._global, 3600, now)
            client = self._clients[client_id]
            self._prune(client, self.window, now)
            if len(client) >= self.per_client:
                retry = int(self.window - (now - client[0])) + 1
                raise RateLimitExceeded(
                    f"You have reached the limit of {self.per_client} analyses per "
                    f"{max(1, self.window // 60)} minutes. Please try again in about {max(1, retry // 60)} minute(s).",
                    retry,
                )
            if len(self._global) >= self.global_per_hour:
                raise RateLimitExceeded(
                    "The free service has reached its hourly capacity. Please try again later.", 600
                )
            client.append(now)
            self._global.append(now)
            if len(self._clients) > 5000:  # bound memory
                for key in [k for k, v in self._clients.items() if not v][:1000]:
                    self._clients.pop(key, None)

    def release_credit(self, client_id: str) -> None:
        """Give back a slot when a request failed before reaching the model."""
        with self._lock:
            if self._clients.get(client_id):
                self._clients[client_id].pop()
            if self._global:
                self._global.pop()

    def acquire_slot(self, timeout: float = 2.0) -> bool:
        return self._sem.acquire(timeout=timeout)

    def release_slot(self) -> None:
        try:
            self._sem.release()
        except ValueError:
            pass
