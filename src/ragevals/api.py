"""HTTP API and demo UI.

GET  /               demo page (Compare / Evals / Ask)
GET  /search         one retriever configuration
GET  /api/compare    every configuration side by side, with per-stage ranks and latency
GET  /api/evals      the committed benchmark results
POST /ask            grounded answer with citations checked by code (needs GEMINI_API_KEY)
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import corpus, db, turnstile
from .answer import LLM, GeminiLLM, answer
from .config import ROOT, settings
from .events import EventLog, request_meta
from .pipeline import CONFIGS, Stack, stack
from .ratelimit import Limit, RateLimiter, client_ip
from .retrieve import Hit

RetrieverName = Literal["lexical", "vector", "vector-no-header", "hybrid", "hybrid+rerank"]
assert set(RetrieverName.__args__) == set(CONFIGS)  # type: ignore[attr-defined]

STATIC = Path(__file__).parent / "static"
RESULTS = ROOT / "evals" / "results"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the ONNX models in the background so the first visitor does not wait for them.
    if settings().warmup:
        threading.Thread(
            target=lambda: _search(get_stack(), "hybrid+rerank", "warm up", 1), daemon=True
        ).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="hybrid-rag-evals",
    description="Hybrid retrieval over FDA drug labels. Research information, not medical advice.",
    version="0.1.0",
)

CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://challenges.cloudflare.com; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
    "frame-src https://challenges.cloudflare.com; frame-ancestors 'none'"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("x-content-type-options", "nosniff")
    response.headers.setdefault("referrer-policy", "strict-origin-when-cross-origin")
    if request.url.path == "/":
        # the demo page is one self-contained document; /docs keeps FastAPI's own CDN assets
        response.headers.setdefault("content-security-policy", CSP)
        response.headers.setdefault("x-frame-options", "DENY")
    return response


# One connection and CPU-bound models: searches run one at a time.
_search_lock = threading.Lock()


@lru_cache
def get_stack() -> Stack:
    return stack(settings())


@lru_cache
def get_urls() -> dict[str, str]:
    return {label.slug: label.url for label in corpus.load(settings().corpus_path)}


@lru_cache
def get_llm() -> LLM | None:
    s = settings()
    return GeminiLLM(s.gemini_api_key, s.gemini_model) if s.gemini_api_key else None


@lru_cache
def limiters() -> dict[str, RateLimiter]:
    s = settings()
    return {
        "ask": RateLimiter(Limit(s.ask_per_ip_per_hour, 3600, s.ask_daily_cap)),
        "search": RateLimiter(Limit(s.search_per_ip_per_min, 60, s.search_daily_cap)),
    }


def limit(kind: str, cost: int = 1):
    def check(request: Request) -> None:
        ip = client_ip(
            request.headers, request.client.host if request.client else None, settings().trust_proxy
        )
        verdict = limiters()[kind].check(ip, cost)
        if not verdict.ok:
            raise HTTPException(429, verdict.reason, headers={"retry-after": str(verdict.retry_after_s)})

    return check


class HitOut(BaseModel):
    id: str
    drug: str
    section: str
    text: str
    score: float
    ranks: dict[str, int] = Field(description="1-based rank in each stage that returned this chunk")
    url: str | None


def _out(h: Hit, urls: dict[str, str]) -> HitOut:
    return HitOut(
        id=h.id,
        drug=h.slug,
        section=h.section,
        text=h.body,
        score=h.score,
        ranks=h.sources,
        url=urls.get(h.slug),
    )


_cache: OrderedDict[tuple[str, str, int], list[Hit]] = OrderedDict()


def _search(st: Stack, name: str, q: str, k: int) -> tuple[list[Hit], float]:
    """Serialized (one connection, CPU-bound models) and cached: repeated demo queries are free.
    A dropped database connection is rebuilt once instead of failing until restart."""
    key = (name, q.strip().lower(), k)
    with _search_lock:
        started = time.perf_counter()
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key], 0.0
        try:
            hits = st.build(name).search(q, k)
        except psycopg.OperationalError:
            # reconnect only the database; keep the loaded models
            st.conn = db.connect(settings().database_url)
            hits = st.build(name).search(q, k)
        _cache[key] = hits
        if len(_cache) > 512:
            _cache.popitem(last=False)
        return hits, round((time.perf_counter() - started) * 1000, 1)


class SearchOut(BaseModel):
    retriever: str
    hits: list[HitOut]
    ms: float


class CompareOut(BaseModel):
    query: str
    results: list[SearchOut]


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: RetrieverName = "hybrid+rerank"
    k: int = Field(default=6, ge=1, le=10)


class AskOut(BaseModel):
    answer: str
    citations: list[dict]
    invalid_citations: list[int]
    uncited: bool = Field(description="True when the answer cites nothing and is not the abstention")
    retrieved: list[HitOut]
    retrieval_ms: float
    llm_ms: float


def _meta(request: Request) -> dict[str, str | None]:
    peer = request.client.host if request.client else None
    return request_meta(request.headers, client_ip(request.headers, peer, settings().trust_proxy))


@lru_cache
def get_events() -> EventLog:
    return EventLog(settings().analytics_database_url, "rag")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def page(request: Request) -> HTMLResponse:
    if request.method == "GET":
        get_events().record("page", **_meta(request))
    return HTMLResponse(_page_html())


@lru_cache
def _page_html() -> str:
    """The page with the Turnstile site key filled in ('' = widget off)."""
    s = settings()
    key = s.turnstile_sitekey if (s.turnstile_sitekey and s.turnstile_secret) else ""
    return (STATIC / "index.html").read_text(encoding="utf-8").replace("__TS_KEY__", key)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/search", response_model=SearchOut, dependencies=[Depends(limit("search"))])
def search(
    request: Request,
    st: Annotated[Stack, Depends(get_stack)],
    urls: Annotated[dict[str, str], Depends(get_urls)],
    q: Annotated[str, Query(min_length=2, max_length=500)],
    retriever: RetrieverName = "hybrid+rerank",
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> SearchOut:
    hits, ms = _search(st, retriever, q, k)
    get_events().record(
        "search",
        question=q,
        detail={"retriever": retriever, "top": [h.id for h in hits[:3]]},
        ms=int(ms),
        ok=True,
        **_meta(request),
    )
    return SearchOut(retriever=retriever, hits=[_out(h, urls) for h in hits], ms=ms)


@app.get(
    "/api/compare", response_model=CompareOut, dependencies=[Depends(limit("search", cost=len(CONFIGS)))]
)
def compare(
    request: Request,
    st: Annotated[Stack, Depends(get_stack)],
    urls: Annotated[dict[str, str], Depends(get_urls)],
    q: Annotated[str, Query(min_length=2, max_length=500)],
    k: Annotated[int, Query(ge=1, le=10)] = 5,
) -> CompareOut:
    results = []
    for name in CONFIGS:
        hits, ms = _search(st, name, q, k)
        results.append(SearchOut(retriever=name, hits=[_out(h, urls) for h in hits], ms=ms))
    get_events().record(
        "compare",
        question=q,
        detail={r.retriever: [h.id for h in r.hits[:1]] for r in results},
        ms=int(sum(r.ms for r in results)),
        ok=True,
        **_meta(request),
    )
    return CompareOut(query=q, results=results)


@lru_cache
def _eval_results() -> dict:
    runs = {}
    for name in CONFIGS:
        path = RESULTS / f"{name}.json"
        if path.exists():
            runs[name] = json.loads(path.read_text(encoding="utf-8"))
    return {"configs": [c for c in CONFIGS if c in runs], "runs": runs}


@app.get("/api/evals")
def evals() -> dict:
    return _eval_results()


def human(request: Request) -> None:
    """Turnstile check (when configured). Runs before the rate limit, so a missing token costs no quota."""
    cfg = settings()
    if cfg.turnstile_sitekey and cfg.turnstile_secret:
        peer = request.client.host if request.client else None
        token = request.headers.get("cf-turnstile-response")
        if not turnstile.verify(
            cfg.turnstile_secret, token, client_ip(request.headers, peer, cfg.trust_proxy)
        ):
            raise HTTPException(403, "Security check not passed yet. Wait a moment and ask again.")


@app.post("/ask", response_model=AskOut, dependencies=[Depends(human), Depends(limit("ask"))])
def ask(
    request: Request,
    body: AskIn,
    st: Annotated[Stack, Depends(get_stack)],
    urls: Annotated[dict[str, str], Depends(get_urls)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> AskOut:
    if llm is None:
        raise HTTPException(
            503, "No LLM configured: set GEMINI_API_KEY to enable /ask. /search works without it."
        )
    hits, retrieval_ms = _search(st, body.retriever, body.question, body.k)
    started = time.perf_counter()
    try:
        result = answer(body.question, hits, llm, urls)
    except RuntimeError as err:
        get_events().record(
            "ask",
            question=body.question,
            detail={"retriever": body.retriever, "error": str(err)[:200]},
            ok=False,
            **_meta(request),
        )
        raise HTTPException(502, f"The language model is unavailable right now ({err}).") from err
    llm_ms = round((time.perf_counter() - started) * 1000, 1)
    get_events().record(
        "ask",
        question=body.question,
        detail={
            "retriever": body.retriever,
            "citations": len(result.citations),
            "uncited": result.uncited,
            "invalid": result.invalid_citations,
            "drugs": sorted({h.slug for h in hits}),
        },
        ms=int(retrieval_ms + llm_ms),
        ok=not result.uncited,
        **_meta(request),
    )
    return AskOut(
        answer=result.text,
        citations=result.citations,
        invalid_citations=result.invalid_citations,
        uncited=result.uncited,
        retrieved=[_out(h, urls) for h in hits],
        retrieval_ms=retrieval_ms,
        llm_ms=llm_ms,
    )
