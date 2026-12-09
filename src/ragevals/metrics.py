"""Retrieval metrics over binary relevance. Pure functions, unit-tested."""

from __future__ import annotations

import math
from collections.abc import Sequence


def hit_at_k(relevant: Sequence[bool], k: int) -> float:
    return 1.0 if any(relevant[:k]) else 0.0


def reciprocal_rank(relevant: Sequence[bool], k: int = 10) -> float:
    for i, r in enumerate(relevant[:k], start=1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: Sequence[bool], total_relevant: int, k: int = 10) -> float:
    """Binary nDCG. The ideal ranking puts min(total_relevant, k) relevant results first."""
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(relevant[:k], start=1) if r)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(total_relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def entity_recall(found: Sequence[set[str]], targets: Sequence[str], k: int) -> float:
    """Share of target drugs with at least one relevant result in the top k.
    found[i] = drugs for which result i is relevant."""
    if not targets:
        return 0.0
    covered: set[str] = set().union(*found[:k]) if found[:k] else set()
    return len(covered & set(targets)) / len(set(targets))
