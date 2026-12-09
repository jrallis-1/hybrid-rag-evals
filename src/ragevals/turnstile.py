"""Cloudflare Turnstile: a human check on /ask (the endpoint that spends model calls).

Off unless both TURNSTILE_SITEKEY and TURNSTILE_SECRET are set. /search stays open for the
medinfo agent, which calls it server-to-server.
"""

from __future__ import annotations

import httpx

VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"


def verify(secret: str, token: str | None, ip: str | None = None, client: httpx.Client | None = None) -> bool:
    if not token or len(token) > 2048:
        return False
    data = {"secret": secret, "response": token}
    if ip and ip != "unknown":
        data["remoteip"] = ip
    try:
        if client is not None:
            return bool(client.post(VERIFY_URL, data=data).json().get("success"))
        with httpx.Client(timeout=8) as http:
            return bool(http.post(VERIFY_URL, data=data).json().get("success"))
    except Exception:
        return False  # fail closed
