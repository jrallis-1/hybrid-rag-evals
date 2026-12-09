"""HTTP API: /search (any retriever configuration) and /ask (grounded answer with citations)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import corpus
from .answer import LLM, GeminiLLM, answer
from .config import settings
from .pipeline import CONFIGS, Stack, stack
from .retrieve import Hit

RetrieverName = Literal["lexical", "vector", "vector-no-header", "hybrid", "hybrid+rerank"]
assert set(RetrieverName.__args__) == set(CONFIGS)  # type: ignore[attr-defined]

app = FastAPI(
    title="hybrid-rag-evals",
    description="Hybrid retrieval over FDA drug labels. Research information, not medical advice.",
    version="0.1.0",
)


@lru_cache
def get_stack() -> Stack:
    return stack(settings())


@lru_cache
def get_urls() -> dict[str, str]:
    return {label.slug: label.url for label in corpus.load(settings().corpus_path)}


def get_llm() -> LLM | None:
    s = settings()
    return GeminiLLM(s.gemini_api_key, s.gemini_model) if s.gemini_api_key else None


class HitOut(BaseModel):
    id: str
    drug: str
    section: str
    text: str
    score: float
    ranks: dict[str, int] = Field(description="1-based rank in each stage that returned this chunk")
    url: str | None


class SearchOut(BaseModel):
    retriever: str
    hits: list[HitOut]


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    retriever: RetrieverName = "hybrid+rerank"
    k: int = Field(default=6, ge=1, le=10)


class AskOut(BaseModel):
    answer: str
    citations: list[dict]
    invalid_citations: list[int]
    retrieved: list[HitOut]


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


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/search", response_model=SearchOut)
def search(
    st: Annotated[Stack, Depends(get_stack)],
    urls: Annotated[dict[str, str], Depends(get_urls)],
    q: Annotated[str, Query(min_length=2, max_length=500)],
    retriever: RetrieverName = "hybrid+rerank",
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> SearchOut:
    return SearchOut(retriever=retriever, hits=[_out(h, urls) for h in st.build(retriever).search(q, k)])


@app.post("/ask", response_model=AskOut)
def ask(
    body: AskIn,
    st: Annotated[Stack, Depends(get_stack)],
    urls: Annotated[dict[str, str], Depends(get_urls)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> AskOut:
    if llm is None:
        raise HTTPException(
            503, "No LLM configured: set GEMINI_API_KEY to enable /ask. /search works without it."
        )
    hits = st.build(body.retriever).search(body.question, body.k)
    result = answer(body.question, hits, llm, urls)
    return AskOut(
        answer=result.text,
        citations=result.citations,
        invalid_citations=result.invalid_citations,
        retrieved=[_out(h, urls) for h in hits],
    )
