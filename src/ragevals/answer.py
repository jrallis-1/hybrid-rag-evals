"""Grounded answers with citations. The LLM is optional and pluggable.

The prompt asks for answers from the retrieved label text only, with [n] citations,
and an explicit "not in the provided labels" when the context does not cover it.
Code then checks the citations: any [n] that does not point at a retrieved chunk is
reported, and citations are mapped to DailyMed URLs by code, never by the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .retrieve import Hit

SYSTEM = """You answer questions about FDA prescribing information.
Use ONLY the numbered label excerpts provided. Cite every claim with [n].
If the excerpts do not answer the question, say: "The provided labels do not cover this."
Be concise. This is information from drug labels, not medical advice."""


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def complete(self, system: str, prompt: str) -> str:
        from google.genai import types

        res = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.0),
        )
        return res.text or ""


@dataclass
class Answer:
    text: str
    citations: list[dict]
    invalid_citations: list[int]


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.header}\n{h.body}" for i, h in enumerate(hits, start=1)]
    return "Label excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def check_citations(text: str, hits: list[Hit], urls: dict[str, str]) -> Answer:
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    valid = [n for n in cited if 1 <= n <= len(hits)]
    return Answer(
        text=text,
        citations=[
            {"n": n, "chunk": hits[n - 1].id, "drug": hits[n - 1].slug, "url": urls.get(hits[n - 1].slug)}
            for n in valid
        ],
        invalid_citations=[n for n in cited if n not in valid],
    )


def answer(question: str, hits: list[Hit], llm: LLM, urls: dict[str, str]) -> Answer:
    if not hits:
        return Answer("The provided labels do not cover this.", [], [])
    return check_citations(llm.complete(SYSTEM, build_prompt(question, hits)), hits, urls)
