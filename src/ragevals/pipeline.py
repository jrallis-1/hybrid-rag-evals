"""Wires settings, models and storage into ready-to-use retrievers."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from . import corpus, db
from .chunking import chunk_labels
from .config import Settings
from .models import CrossEncoderReranker, Embedder, FastEmbedder, Reranker
from .retrieve import HybridRetriever, LexicalRetriever, RerankRetriever, Retriever, VectorRetriever


def _cached_embed(
    embedder: Embedder, texts: list[str], cache_dir: Path | None, model: str
) -> list[np.ndarray]:
    """Embeddings are deterministic for (model, texts), so they are cached on disk.
    Local CPU embedding of the corpus takes minutes; a cache hit takes milliseconds."""
    if cache_dir is None:
        return embedder.embed_documents(texts)
    key = hashlib.sha256("\x1e".join([model, *texts]).encode()).hexdigest()[:16]
    path = cache_dir / f"{key}.npy"
    if path.exists():
        return list(np.load(path))
    vectors = embedder.embed_documents(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(vectors, dtype=np.float32))
    return vectors


def ingest(
    s: Settings,
    embedder: Embedder | None = None,
    labels: list[corpus.Label] | None = None,
    use_cache: bool = True,
) -> dict[str, float]:
    emb: Embedder = embedder or FastEmbedder(s)
    labels = labels if labels is not None else corpus.load(s.corpus_path)
    chunks = chunk_labels(labels, s.chunk_words, s.chunk_overlap)
    cache = s.model_cache.parent / "embeddings" if use_cache else None

    t0 = time.perf_counter()
    with_header = _cached_embed(emb, [c.text(with_header=True) for c in chunks], cache, s.embed_model)
    body_only = _cached_embed(emb, [c.text(with_header=False) for c in chunks], cache, s.embed_model)
    embed_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with db.connect(s.database_url) as conn:
        db.create_schema(conn, emb.dim)
        db.insert_chunks(conn, chunks, with_header, body_only)
        db.create_indexes(conn)
        n = db.count(conn)
    return {
        "labels": len(labels),
        "chunks": n,
        "embed_seconds": round(embed_s, 1),
        "index_seconds": round(time.perf_counter() - t1, 1),
    }


@dataclass
class Stack:
    """Every retriever configuration the harness compares, sharing one connection and model set."""

    conn: psycopg.Connection
    embedder: Embedder
    reranker: Reranker

    def build(self, name: str) -> Retriever:
        vector = VectorRetriever(self.conn, self.embedder)
        lexical = LexicalRetriever(self.conn)
        hybrid = HybridRetriever([vector, lexical])
        configs: dict[str, Retriever] = {
            "lexical": lexical,
            "vector": vector,
            "vector-no-header": VectorRetriever(self.conn, self.embedder, with_header=False),
            "hybrid": hybrid,
            "hybrid+rerank": RerankRetriever(hybrid, self.reranker),
        }
        if name not in configs:
            raise KeyError(f"unknown retriever {name!r}; choose from {', '.join(configs)}")
        return configs[name]


CONFIGS = ["lexical", "vector", "vector-no-header", "hybrid", "hybrid+rerank"]


def stack(s: Settings) -> Stack:
    return Stack(db.connect(s.database_url), FastEmbedder(s), CrossEncoderReranker(s))
