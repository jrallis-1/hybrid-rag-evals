"""Usage events (who used the demo, what they asked) written to Postgres in the background.

Fire-and-forget: requests only put an event on a bounded queue; one daemon thread writes it.
No URL configured, a full queue or a database error = the event is dropped, never the request.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import queue
import random
import re
import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg

DDL = """
CREATE TABLE IF NOT EXISTS events (
  id         bigserial PRIMARY KEY,
  at         timestamptz NOT NULL DEFAULT now(),
  app        text NOT NULL,
  action     text NOT NULL,
  question   text,
  detail     jsonb,
  ms         integer,
  ok         boolean,
  ip         text,
  country    text,
  referrer   text,
  user_agent text
);
CREATE INDEX IF NOT EXISTS events_at ON events (at DESC);
CREATE INDEX IF NOT EXISTS events_app_at ON events (app, at DESC);
"""

COUNTRY_RE = re.compile(r"[A-Z0-9]{2}")
MAX_DETAIL = 2000

INSERT = """INSERT INTO events (app, action, question, detail, ms, ok, ip, country, referrer, user_agent)
            VALUES (%(app)s, %(action)s, %(question)s, %(detail)s, %(ms)s, %(ok)s, %(ip)s, %(country)s,
                    %(referrer)s, %(user_agent)s)"""


def request_meta(headers: Any, ip: str | None = None) -> dict[str, str | None]:
    """Pass ip = the client IP the rate limiter uses (it knows whether proxy headers are trusted);
    without it, X-Real-IP from our proxy is used. Cloudflare adds the country. Junk is dropped."""

    def clip(value: str | None, n: int = 300) -> str | None:
        return value[:n] if value else None

    fwd = headers.get("x-forwarded-for")
    raw = ip or headers.get("x-real-ip") or (fwd.split(",")[0].strip() if fwd else None)
    try:
        valid_ip = str(ipaddress.ip_address(raw)) if raw else None
    except ValueError:
        valid_ip = None
    country = (headers.get("cf-ipcountry") or "").upper()
    return {
        "ip": valid_ip,
        "country": country if COUNTRY_RE.fullmatch(country) else None,
        "referrer": clip(headers.get("referer")),
        "user_agent": clip(headers.get("user-agent")),
    }


def bound_detail(detail: Any) -> str | None:
    """Serialized detail, replaced by a truncated string when over 2 KB."""
    if detail is None:
        return None
    text = json.dumps(detail)
    return text if len(text) <= MAX_DETAIL else json.dumps({"truncated": text[:MAX_DETAIL]})


class EventLog:
    """Bounded on every side: queue size, events per second, page views once per IP per window."""

    def __init__(
        self,
        url: str | None,
        app: str,
        max_queue: int = 1000,
        per_second: int = 20,
        page_dedupe_s: float = 1800,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.url, self.app = url, app
        self._q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._per_second, self._dedupe_s, self._clock = per_second, page_dedupe_s, clock
        self._second, self._count = -1, 0
        self._seen: dict[str, float] = {}

    def _admit(self, action: str, ip: str | None) -> bool:
        now = self._clock()
        with self._lock:
            if action in ("page", "visit"):
                key = f"{action}|{ip}"
                last = self._seen.get(key)
                if last is not None and now - last < self._dedupe_s:
                    return False
                self._seen[key] = now
                if len(self._seen) > 10_000:
                    self._seen = {k: t for k, t in self._seen.items() if now - t < self._dedupe_s}
                    if len(self._seen) > 10_000:
                        self._seen.clear()
            second = int(now)
            if second != self._second:
                self._second, self._count = second, 0
            self._count += 1
            return self._count <= self._per_second

    def record(self, action: str, **fields: Any) -> None:
        if not self.url:
            return
        try:
            if not self._admit(action, fields.get("ip")):
                return
            event = {
                "app": self.app,
                "action": action,
                "question": (fields.get("question") or None) and str(fields["question"])[:2000],
                "detail": bound_detail(fields.get("detail")),
                "ms": fields.get("ms"),
                "ok": fields.get("ok"),
                **{k: fields.get(k) for k in ("ip", "country", "referrer", "user_agent")},
            }
            self._q.put_nowait(event)
        except Exception:
            return  # full queue or bad input: drop the event, never the request
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="event-log", daemon=True)
                self._thread.start()

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(
            self.url,  # type: ignore[arg-type]
            autocommit=True,
            connect_timeout=3,
            options="-c statement_timeout=3000",
            keepalives=1,
            keepalives_idle=30,
            tcp_user_timeout=10000,
        )
        conn.execute(DDL)
        return conn

    def _run(self) -> None:
        conn: psycopg.Connection | None = None
        while True:
            event = self._q.get()
            try:
                if conn is None or conn.closed:
                    conn = self._connect()
                conn.execute(INSERT, event)
                if random.random() < 0.01:
                    conn.execute("DELETE FROM events WHERE at < now() - interval '90 days'")
            except psycopg.OperationalError:
                # connection trouble: drop this event and reconnect on the next one
                if conn is not None:
                    with contextlib.suppress(Exception):
                        conn.close()
                conn = None
            except Exception:
                pass  # bad row (e.g. DataError): drop it, keep the connection

    def flush(self, timeout: float = 5.0) -> None:
        """For tests: wait until the queue is drained."""
        end = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.05)
        time.sleep(0.2)
