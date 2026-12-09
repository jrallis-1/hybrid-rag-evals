"""Retrievers: vector, lexical, hybrid (reciprocal rank fusion) and an optional rerank stage.

All return the same `Hit` list, so the eval harness can compare them on equal terms.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import psycopg

from .models import Embedder, Reranker


@dataclass(frozen=True)
class Hit:
    id: str
    slug: str
    section: str
    header: str
    body: str
    score: float
    sources: dict[str, int] = field(default_factory=dict)  # retriever -> 1-based rank


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


_COLS = "id, slug, section, header, body"


def _hits(rows: Sequence[tuple], source: str) -> list[Hit]:
    return [Hit(r[0], r[1], r[2], r[3], r[4], float(r[5]), {source: i + 1}) for i, r in enumerate(rows)]


class VectorRetriever:
    def __init__(
        self, conn: psycopg.Connection, embedder: Embedder, ef_search: int = 100, with_header: bool = True
    ):
        self.conn, self.embedder, self.ef_search = conn, embedder, ef_search
        self.column = "embedding" if with_header else "embedding_body"
        self.name = "vector" if with_header else "vector(no-header)"

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.embedder.embed_query(query)
        with self.conn.transaction():
            # SET LOCAL needs a transaction; recall of HNSW rises with ef_search
            self.conn.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
            rows = self.conn.execute(
                f"SELECT {_COLS}, 1 - ({self.column} <=> %s) AS score FROM chunks "
                f"ORDER BY {self.column} <=> %s LIMIT %s",
                (q, q, k),
            ).fetchall()
        return _hits(rows, self.name)


class LexicalRetriever:
    """Postgres full-text search. Terms are OR-ed (natural questions rarely match every word)
    and ranked with ts_rank_cd, header terms weighted higher. Not true BM25, but the same idea:
    exact terms, term frequency, length normalization."""

    name = "lexical"

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rows = self.conn.execute(
            f"""
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')::tsquery AS tsq
            )
            SELECT {_COLS}, ts_rank_cd(tsv, q.tsq, 1) AS score
            FROM chunks, q
            WHERE q.tsq IS NOT NULL AND tsv @@ q.tsq
            ORDER BY score DESC, id
            LIMIT %s
            """,
            (query, k),
        ).fetchall()
        return _hits(rows, self.name)


def rrf_fuse(rankings: Sequence[list[Hit]], k: int = 10, rrf_k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score = sum(1 / (rrf_k + rank)). Needs no score calibration
    between retrievers, which is why it is a robust default for hybrid search."""
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    sources: dict[str, dict[str, int]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (rrf_k + rank)
            first.setdefault(hit.id, hit)
            sources.setdefault(hit.id, {}).update(hit.sources)
    ordered = sorted(scores, key=lambda i: (-scores[i], i))[:k]
    return [replace(first[i], score=scores[i], sources=sources[i]) for i in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], candidates: int = 50, rrf_k: int = 60):
        self.retrievers, self.candidates, self.rrf_k = retrievers, candidates, rrf_k

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rankings = [r.search(query, self.candidates) for r in self.retrievers]
        return rrf_fuse(rankings, k=k, rrf_k=self.rrf_k)


class RerankRetriever:
    """Second stage: a cross-encoder re-scores the top candidates of a first-stage retriever."""

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 30, with_header: bool = True):
        self.base, self.reranker, self.candidates, self.with_header = base, reranker, candidates, with_header
        self.name = f"{base.name}+rerank"

    def search(self, query: str, k: int = 10) -> list[Hit]:
        pool = self.base.search(query, self.candidates)
        if not pool:
            return []
        texts = [f"{h.header}\n{h.body}" if self.with_header else h.body for h in pool]
        scores = self.reranker.score(query, texts)
        ranked = sorted(zip(pool, scores, strict=True), key=lambda p: -p[1])[:k]
        return [
            replace(h, score=s, sources={**h.sources, "rerank": i + 1}) for i, (h, s) in enumerate(ranked)
        ]


def timed(retriever: Retriever, query: str, k: int) -> tuple[list[Hit], float]:
    start = time.perf_counter()
    hits = retriever.search(query, k)
    return hits, (time.perf_counter() - start) * 1000
