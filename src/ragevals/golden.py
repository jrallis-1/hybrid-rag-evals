"""Golden set loading and rule-based relevance."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CLASSES = ["lookup", "paraphrase", "keyword", "reverse", "comparison"]


@dataclass(frozen=True)
class Item:
    id: str
    cls: str
    question: str
    drugs: tuple[str, ...]
    sections: tuple[str, ...] = ()
    evidence: re.Pattern[str] | None = field(default=None, compare=False)

    def is_relevant(self, slug: str, section: str, body: str) -> bool:
        if slug not in self.drugs:
            return False
        if self.sections and section not in self.sections:
            return False
        return self.evidence is None or bool(self.evidence.search(body))


def load(path: Path) -> list[Item]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = []
    for r in raw:
        if r["class"] not in CLASSES:
            raise ValueError(f"{r['id']}: unknown class {r['class']!r}")
        items.append(
            Item(
                id=r["id"],
                cls=r["class"],
                question=r["q"],
                drugs=tuple(r["drugs"]),
                sections=tuple(r.get("sections", [])),
                evidence=re.compile(r["evidence"], re.IGNORECASE) if r.get("evidence") else None,
            )
        )
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    return items


def validate(items: Iterable[Item], chunks: Iterable[tuple[str, str, str]]) -> list[str]:
    """Every (item, drug) pair must have at least one relevant chunk in the corpus."""
    chunks = list(chunks)
    problems = []
    for item in items:
        for drug in item.drugs:
            if not any(item.is_relevant(s, sec, b) for s, sec, b in chunks if s == drug):
                problems.append(f"{item.id}: no relevant chunk for {drug}")
    return problems
