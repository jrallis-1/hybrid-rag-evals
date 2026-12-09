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

    def check(self, ip: str) -> Verdict:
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
            if len(q) >= self.limit.per_ip:
                retry = int(q[0] + self.limit.window_s - t) + 1
                return Verdict(False, f"Too many requests. Try again in {retry} s.", retry)
            q.append(t)
            self._count += 1
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > t - self.limit.window_s}
            return Verdict(True)


def client_ip(headers: dict[str, str] | object, peer: str | None, trust_proxy: bool) -> str:
    """Behind Cloudflare/nginx the visitor IP is in a header; otherwise use the socket peer."""
    get = getattr(headers, "get", None)
    if trust_proxy and get:
        for h in ("cf-connecting-ip", "x-real-ip"):
            if value := get(h):
                return str(value)
        if fwd := get("x-forwarded-for"):
            return str(fwd).split(",")[0].strip()
    return peer or "unknown"
