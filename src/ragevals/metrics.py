"""Retrieval metrics over binary relevance. Pure functions, unit-tested."""

from __future__ import annotations

import math
import random
import statistics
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


def bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 7) -> tuple[float, float]:
    """95% bootstrap interval of the mean. With 12 questions per class, intervals are wide:
    that is the honest size of the uncertainty, and the reason to read small gaps as noise."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 7
) -> tuple[float, float, float]:
    """Mean difference a-b over the same questions, with a 95% paired bootstrap interval.
    If the interval contains 0, the difference is not distinguishable from noise."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return statistics.fmean(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1]
