"""Deterministic stand-ins for the ONNX models: fast, no downloads, still meaningful.
The fake embedder hashes words into buckets, so texts sharing words are similar."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from ragevals.corpus import Label

WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


class HashEmbedder:
    dim = 64

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for t in _tokens(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class OverlapReranker:
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(_tokens(query))
        return [float(len(q & set(_tokens(t)))) for t in texts]


def label(slug: str, brand: str, generic: str, **sections: str) -> Label:
    return Label(
        slug=slug,
        brand=brand,
        generic=generic,
        set_id=f"set-{slug}",
        effective_date="2026-01-01",
        sections=sections,
    )


MINI_CORPUS = [
    label(
        "metformin",
        "Glucophage",
        "metformin hydrochloride",
        boxed_warning="WARNING: LACTIC ACIDOSIS. Postmarketing cases of metformin-associated lactic acidosis have resulted in death.",
        contraindications="Severe renal impairment (eGFR below 30 mL/min/1.73 m2). Hypersensitivity to metformin.",
    ),
    label(
        "warfarin",
        "Coumadin",
        "warfarin sodium",
        boxed_warning="WARNING: BLEEDING RISK. Warfarin can cause major or fatal bleeding. Regular INR monitoring is required.",
        drug_interactions="Many drugs interact with warfarin through CYP2C9, CYP1A2 and CYP3A4.",
    ),
    label(
        "carbamazepine",
        "Tegretol",
        "carbamazepine",
        boxed_warning="SERIOUS DERMATOLOGIC REACTIONS AND HLA-B*1502 ALLELE. Stevens-Johnson syndrome and toxic epidermal necrolysis.",
        indications_and_usage="Epilepsy: partial seizures with complex symptomatology. Trigeminal neuralgia.",
    ),
]
