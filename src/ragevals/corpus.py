"""The corpus: a frozen snapshot of FDA prescribing information (openFDA drug labels).

A benchmark is only useful if it does not move under you, so labels are fetched once
into data/corpus.jsonl.gz and committed. `ragevals snapshot` refreshes it on purpose.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

SECTIONS: dict[str, list[str]] = {
    # our name -> openFDA fields (older non-PLR labels use the fallbacks)
    "boxed_warning": ["boxed_warning"],
    "indications_and_usage": ["indications_and_usage"],
    "dosage_and_administration": ["dosage_and_administration"],
    "contraindications": ["contraindications"],
    "warnings_and_cautions": ["warnings_and_cautions", "warnings", "precautions"],
    "adverse_reactions": ["adverse_reactions"],
    "drug_interactions": ["drug_interactions"],
    "use_in_specific_populations": ["use_in_specific_populations", "pregnancy"],
    "mechanism_of_action": ["mechanism_of_action"],
    "overdosage": ["overdosage"],
}
MAX_SECTION_CHARS = 8000

# slug -> (openFDA field, search value). Brand search where the generic is ambiguous.
DRUGS: dict[str, tuple[str, str]] = {
    "metformin": ("generic_name", "metformin hydrochloride"),
    "semaglutide": ("brand_name", "Ozempic"),
    "empagliflozin": ("brand_name", "Jardiance"),
    "sitagliptin": ("brand_name", "Januvia"),
    "levothyroxine": ("generic_name", "levothyroxine sodium"),
    "atorvastatin": ("generic_name", "atorvastatin calcium"),
    "simvastatin": ("generic_name", "simvastatin"),
    "lisinopril": ("generic_name", "lisinopril"),
    "losartan": ("generic_name", "losartan potassium"),
    "amlodipine": ("generic_name", "amlodipine besylate"),
    "metoprolol": ("generic_name", "metoprolol succinate"),
    "hydrochlorothiazide": ("generic_name", "hydrochlorothiazide"),
    "furosemide": ("generic_name", "furosemide"),
    "warfarin": ("generic_name", "warfarin sodium"),
    "apixaban": ("brand_name", "Eliquis"),
    "clopidogrel": ("generic_name", "clopidogrel bisulfate"),
    "sertraline": ("generic_name", "sertraline hydrochloride"),
    "citalopram": ("generic_name", "citalopram hydrobromide"),
    "fluoxetine": ("generic_name", "fluoxetine hydrochloride"),
    "bupropion": ("generic_name", "bupropion hydrochloride"),
    "quetiapine": ("generic_name", "quetiapine fumarate"),
    "lithium": ("generic_name", "lithium carbonate"),
    "carbamazepine": ("generic_name", "carbamazepine"),
    "lamotrigine": ("generic_name", "lamotrigine"),
    "valproate": ("generic_name", "divalproex sodium"),
    "levetiracetam": ("generic_name", "levetiracetam"),
    "gabapentin": ("generic_name", "gabapentin"),
    "ibuprofen": ("generic_name", "ibuprofen"),
    "naproxen": ("generic_name", "naproxen"),
    "tramadol": ("generic_name", "tramadol hydrochloride"),
    "oxycodone": ("generic_name", "oxycodone hydrochloride"),
    "ciprofloxacin": ("generic_name", "ciprofloxacin"),
    "levofloxacin": ("generic_name", "levofloxacin"),
    "amoxicillin": ("generic_name", "amoxicillin"),
    "azithromycin": ("generic_name", "azithromycin"),
    "doxycycline": ("generic_name", "doxycycline hyclate"),
    "prednisone": ("generic_name", "prednisone"),
    "omeprazole": ("generic_name", "omeprazole"),
    "montelukast": ("generic_name", "montelukast sodium"),
    "albuterol": ("generic_name", "albuterol sulfate"),
    "isotretinoin": ("generic_name", "isotretinoin"),
    "methotrexate": ("generic_name", "methotrexate"),
    "allopurinol": ("generic_name", "allopurinol"),
    "sildenafil": ("brand_name", "Viagra"),
}


@dataclass(frozen=True)
class Label:
    slug: str
    brand: str
    generic: str
    set_id: str
    effective_date: str
    sections: dict[str, str]

    @property
    def url(self) -> str:
        return f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={self.set_id}"


def _clean(parts: list[str]) -> str:
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return text[:MAX_SECTION_CHARS]


def _ingredients(label: dict) -> int:
    generics = label.get("openfda", {}).get("generic_name", [""])
    return max(len(re.split(r"\s+and\s+|,\s*", g)) for g in generics)


def fetch_label(client: httpx.Client, slug: str, field: str, value: str) -> Label:
    search = f'openfda.{field}:"{value}" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
    res = client.get("https://api.fda.gov/drug/label.json", params={"search": search, "limit": 100})
    res.raise_for_status()
    results = res.json()["results"]

    def exact(r: dict) -> bool:
        return value.lower() in (v.lower() for v in r.get("openfda", {}).get(field, []))

    # exact name, then single ingredient, then the label with most of our sections, then newest
    results.sort(
        key=lambda r: (
            exact(r),
            -_ingredients(r),
            sum(any(f in r for f in fields) for fields in SECTIONS.values()),
            r.get("effective_time", ""),
        ),
        reverse=True,
    )
    best = results[0]
    sections = {}
    for name, fields in SECTIONS.items():
        for f in fields:
            if isinstance(best.get(f), list) and best[f]:
                sections[name] = _clean(best[f])
                break
    ofda = best.get("openfda", {})
    eff = best.get("effective_time", "")
    return Label(
        slug=slug,
        brand=(ofda.get("brand_name") or [value])[0],
        generic=(ofda.get("generic_name") or [value])[0].lower(),
        set_id=best["set_id"],
        effective_date=f"{eff[:4]}-{eff[4:6]}-{eff[6:]}" if len(eff) == 8 else eff,
        sections=sections,
    )


def snapshot(path: Path) -> list[Label]:
    labels = []
    with httpx.Client(timeout=30, headers={"user-agent": "hybrid-rag-evals/0.1"}) as client:
        for slug, (field, value) in DRUGS.items():
            label = fetch_label(client, slug, field, value)
            labels.append(label)
            print(f"{slug:20} {label.brand[:28]:28} {label.effective_date}  {len(label.sections)} sections")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for label in labels:
            f.write(json.dumps(asdict(label), ensure_ascii=False) + "\n")
    return labels


def load(path: Path) -> list[Label]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [Label(**json.loads(line)) for line in f]


def iter_sections(labels: list[Label]) -> Iterator[tuple[Label, str, str]]:
    for label in labels:
        for section, text in label.sections.items():
            yield label, section, text
