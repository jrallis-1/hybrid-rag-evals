"""Section-aware chunking with contextual headers.

Each chunk stays inside one label section (no chunk mixes 'contraindications' with
'adverse reactions'), and carries a short header naming the drug and section, so a chunk
that says "do not use in patients with..." still knows which drug it belongs to.
The header is an ablation switch in the eval harness.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Label, iter_sections


@dataclass(frozen=True)
class Chunk:
    id: str
    slug: str
    section: str
    ordinal: int
    body: str
    header: str

    def text(self, with_header: bool = True) -> str:
        return f"{self.header}\n{self.body}" if with_header else self.body


def section_title(section: str) -> str:
    return section.replace("_", " ").capitalize()


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_labels(labels: list[Label], size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for label, section, text in iter_sections(labels):
        header = f"{label.brand} ({label.generic}). {section_title(section)}."
        for i, body in enumerate(split_words(text, size, overlap)):
            chunks.append(Chunk(f"{label.slug}:{section}:{i}", label.slug, section, i, body, header))
    return chunks
