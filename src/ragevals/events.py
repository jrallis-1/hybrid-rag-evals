"""Usage events (who used the demo, what they asked) written to Postgres in the background.

Fire-and-forget: requests only put an event on a bounded queue; one daemon thread writes it.
No URL configured, a full queue or a database error = the event is dropped, never the request.
"""

from __future__ import annotations

import json
import queue
import random
import threading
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

INSERT = """INSERT INTO events (app, action, question, detail, ms, ok, ip, country, referrer, user_agent)
            VALUES (%(app)s, %(action)s, %(question)s, %(detail)s, %(ms)s, %(ok)s, %(ip)s, %(country)s,
                    %(referrer)s, %(user_agent)s)"""


def request_meta(headers: Any) -> dict[str, str | None]:
    """Behind our proxy, X-Real-IP is the visitor; Cloudflare adds the country."""

    def clip(value: str | None, n: int = 300) -> str | None:
        return value[:n] if value else None

    fwd = headers.get("x-forwarded-for")
    return {
        "ip": clip(headers.get("x-real-ip") or (fwd.split(",")[0].strip() if fwd else None), 64),
        "country": clip(headers.get("cf-ipcountry"), 8),
        "referrer": clip(headers.get("referer")),
        "user_agent": clip(headers.get("user-agent")),
    }


class EventLog:
    def __init__(self, url: str | None, app: str, max_queue: int = 1000):
        self.url, self.app = url, app
        self._q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None

    def record(self, action: str, **fields: Any) -> None:
        if not self.url:
            return
        event = {
            "app": self.app,
            "action": action,
            "question": (fields.get("question") or None) and str(fields["question"])[:2000],
            "detail": json.dumps(fields["detail"]) if fields.get("detail") is not None else None,
            "ms": fields.get("ms"),
            "ok": fields.get("ok"),
            **{k: fields.get(k) for k in ("ip", "country", "referrer", "user_agent")},
        }
        try:
            self._q.put_nowait(event)
        except queue.Full:
            return
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="event-log", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        conn: psycopg.Connection | None = None
        while True:
            event = self._q.get()
            try:
                if conn is None or conn.closed:
                    conn = psycopg.connect(self.url, autocommit=True, connect_timeout=3)  # type: ignore[arg-type]
                    conn.execute(DDL)
                conn.execute(INSERT, event)
                if random.random() < 0.01:
                    conn.execute("DELETE FROM events WHERE at < now() - interval '90 days'")
            except Exception:
                conn = None  # drop this event; reconnect on the next one

    def flush(self, timeout: float = 5.0) -> None:
        """For tests: wait until the queue is drained."""
        import time

        end = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.05)
        time.sleep(0.2)
