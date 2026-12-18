from __future__ import annotations

from collections import deque
from collections.abc import Callable
import math
import threading
import time


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._monotonic = monotonic
        self._entries: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = self._monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            entries = self._entries.setdefault(key, deque())
            while entries and entries[0] <= cutoff:
                entries.popleft()
            if len(entries) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - entries[0])))
                return False, retry_after
            entries.append(now)
            return True, 0
