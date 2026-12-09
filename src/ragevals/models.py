"""Embedding and reranking models behind small protocols, so tests can swap in fakes."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Protocol

import numpy as np

from .config import Settings


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class FastEmbedder:
    """Local ONNX embeddings (default BAAI/bge-small-en-v1.5, 384 dims, normalized)."""

    def __init__(self, s: Settings):
        self._name = s.embed_model
        self._cache = str(s.model_cache)

    @cached_property
    def _model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self._name, cache_dir=self._cache)

    @cached_property
    def dim(self) -> int:
        return len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        # small batches keep peak memory low on modest hosts; throughput barely changes on CPU
        return list(self._model.embed(list(texts), batch_size=16))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect a retrieval instruction on the query side
        return next(iter(self._model.query_embed(text)))


class CrossEncoderReranker:
    """Local cross-encoder: scores (query, passage) pairs jointly. Slower, more precise."""

    def __init__(self, s: Settings):
        self._name = s.rerank_model
        self._cache = str(s.model_cache)

    @cached_property
    def _model(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(self._name, cache_dir=self._cache)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(x) for x in self._model.rerank(query, list(texts))]
