"""In-memory limits for a single-instance public demo: a sliding window per client IP plus a
global daily cap. State resets on restart; several instances would need Redis or proxy rules."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


@dataclass(frozen=True)
class Limit:
    per_ip: int
    window_s: float
    daily_cap: int


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""
    retry_after_s: int = 0


class RateLimiter:
    def __init__(self, limit: Limit, now: Callable[[], float] = time.time):
        self.limit, self.now = limit, now
        self._hits: dict[str, deque[float]] = {}
        self._day, self._count = "", 0
        self._lock = threading.Lock()

    def check(self, ip: str, cost: int = 1) -> Verdict:
        with self._lock:
            t = self.now()
            today = datetime.fromtimestamp(t, UTC).date()
            if today.isoformat() != self._day:
                self._day, self._count = today.isoformat(), 0
            if self._count >= self.limit.daily_cap:
                midnight = datetime.combine(today + timedelta(days=1), datetime.min.time(), UTC).timestamp()
                return Verdict(
                    False, "The demo's daily limit is reached. Try again tomorrow.", int(midnight - t) + 1
                )
            q = self._hits.setdefault(ip, deque())
            while q and q[0] <= t - self.limit.window_s:
                q.popleft()
            if len(q) + cost > self.limit.per_ip:
                retry = int(q[0] + self.limit.window_s - t) + 1
                return Verdict(False, f"Too many requests. Try again in {retry} s.", retry)
            q.extend([t] * cost)
            self._count += cost
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > t - self.limit.window_s}
            return Verdict(True)


def client_ip(headers: dict[str, str] | object, peer: str | None, trust_proxy: bool) -> str:
    """Behind our proxy, trust the headers it sets (X-Real-IP, then X-Forwarded-For) ahead of
    CF-Connecting-IP, which a client reaching the origin directly could send itself."""
    get = getattr(headers, "get", None)
    if trust_proxy and get:
        if value := get("x-real-ip"):
            return str(value)
        if fwd := get("x-forwarded-for"):
            return str(fwd).split(",")[0].strip()
        if value := get("cf-connecting-ip"):
            return str(value)
    return peer or "unknown"
