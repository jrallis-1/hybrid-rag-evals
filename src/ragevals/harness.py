"""Eval harness: run the golden set through a retriever, score it per class, gate regressions.

The gate is per class on purpose: an average can rise while one kind of question
(say, exact gene names) quietly gets worse. A release must not drop any class.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from . import metrics
from .golden import CLASSES, Item
from .retrieve import Retriever, timed

K = 10
METRICS = ["hit@1", "hit@5", "mrr@10", "ndcg@10", "recall@10"]


@dataclass
class QuestionResult:
    id: str
    cls: str
    question: str
    top: list[str]
    first_relevant_rank: int | None
    scores: dict[str, float]
    latency_ms: float


def total_relevant(item: Item, chunks: list[tuple[str, str, str]]) -> int:
    return sum(item.is_relevant(s, sec, b) for s, sec, b in chunks)


def evaluate_item(item: Item, retriever: Retriever, n_relevant: int) -> QuestionResult:
    hits, ms = timed(retriever, item.question, K)
    rel = [item.is_relevant(h.slug, h.section, h.body) for h in hits]
    found = [{h.slug} if r else set() for h, r in zip(hits, rel, strict=True)]
    first = next((i for i, r in enumerate(rel, start=1) if r), None)
    return QuestionResult(
        id=item.id,
        cls=item.cls,
        question=item.question,
        top=[h.id for h in hits[:5]],
        first_relevant_rank=first,
        scores={
            "hit@1": metrics.hit_at_k(rel, 1),
            "hit@5": metrics.hit_at_k(rel, 5),
            "mrr@10": metrics.reciprocal_rank(rel, K),
            "ndcg@10": metrics.ndcg_at_k(rel, n_relevant, K),
            "recall@10": metrics.entity_recall(found, item.drugs, K),
        },
        latency_ms=ms,
    )


def summarize(results: list[QuestionResult]) -> dict:
    by_class: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        by_class[r.cls].append(r)

    def mean(rs: list[QuestionResult]) -> dict[str, float]:
        return {m: round(statistics.fmean(r.scores[m] for r in rs), 4) for m in METRICS}

    lat = sorted(r.latency_ms for r in results)
    lo, hi = metrics.bootstrap_ci([r.scores[GATE_METRIC] for r in results])
    return {
        "overall": mean(results),
        "overall_ci95": {GATE_METRIC: [round(lo, 4), round(hi, 4)]},
        "classes": {c: mean(by_class[c]) for c in CLASSES if by_class[c]},
        # nearest-rank percentiles
        "latency_ms": {
            "p50": round(lat[math.ceil(0.5 * len(lat)) - 1], 1),
            "p95": round(lat[math.ceil(0.95 * len(lat)) - 1], 1),
        },
        "n": len(results),
    }


def run(items: list[Item], retriever: Retriever, chunks: list[tuple[str, str, str]]) -> dict:
    results = [evaluate_item(i, retriever, total_relevant(i, chunks)) for i in items]
    return {
        "retriever": retriever.name,
        "summary": summarize(results),
        "questions": [asdict(r) for r in results],
    }


# --- regression gate -----------------------------------------------------------------------

GATE_METRIC = "mrr@10"


def gate(current: dict, baseline: dict, tolerance: float = 0.02) -> list[str]:
    """Fail if any class drops more than `tolerance` on the gate metric, or hit@5 drops at all
    beyond tolerance. Returns the list of failures (empty = pass)."""
    failures = []
    for cls, base in baseline["summary"]["classes"].items():
        cur = current["summary"]["classes"].get(cls)
        if cur is None:
            failures.append(f"{cls}: missing from current run")
            continue
        for m in (GATE_METRIC, "hit@5"):
            if cur[m] < base[m] - tolerance:
                failures.append(f"{cls} {m}: {base[m]:.3f} -> {cur[m]:.3f}")
    return failures


def save(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")


def load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- reporting -----------------------------------------------------------------------------


def comparison_table(runs: list[dict], metric: str = GATE_METRIC) -> str:
    """Markdown table: retrievers as rows, classes as columns, for one metric."""
    head = ["retriever", *CLASSES, "overall", "hit@5", "p50 ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        s = r["summary"]
        cells = [f"`{r['retriever']}`"]
        cells += [f"{s['classes'].get(c, {}).get(metric, float('nan')):.3f}" for c in CLASSES]
        cells += [
            f"**{s['overall'][metric]:.3f}**",
            f"{s['overall']['hit@5']:.3f}",
            f"{s['latency_ms']['p50']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def significance(runs: list[dict], reference: str = "vector") -> str:
    """Paired bootstrap of overall MRR@10 against a reference configuration."""
    by_name = {r["retriever"]: r for r in runs}
    if reference not in by_name:
        return ""
    ref = {q["id"]: q["scores"][GATE_METRIC] for q in by_name[reference]["questions"]}
    lines = [
        f"Difference in overall {GATE_METRIC} vs `{reference}` (95% paired bootstrap, not corrected for "
        f"{len(runs) - 1} comparisons; an interval containing 0 is noise):"
    ]
    for r in runs:
        if r["retriever"] == reference:
            continue
        mine = {q["id"]: q["scores"][GATE_METRIC] for q in r["questions"]}
        ids = sorted(ref)
        d, lo, hi = metrics.paired_bootstrap([mine[i] for i in ids], [ref[i] for i in ids])
        excludes_zero = lo > 0 or hi < 0
        borderline = min(abs(lo), abs(hi)) < 0.01
        verdict = (
            ("distinguishable" + (", borderline" if borderline else "")) if excludes_zero else "within noise"
        )
        lines.append(f"- `{r['retriever']}`: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], {verdict}")
    return "\n".join(lines)


def misses(run_result: dict, limit: int = 15) -> str:
    rows = [
        q for q in run_result["questions"] if not q["first_relevant_rank"] or q["first_relevant_rank"] > 3
    ]
    out = [f"Questions where `{run_result['retriever']}` had no relevant result in the top 3:"]
    for q in rows[:limit]:
        rank = q["first_relevant_rank"] or "none in top 10"
        out.append(
            f"- **{q['id']}** ({q['cls']}) {q['question']}  first relevant: {rank}; top: {q['top'][0]}"
        )
    return "\n".join(out)
