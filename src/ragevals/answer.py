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

import httpx

from .retrieve import Hit

SYSTEM = """You answer questions about FDA prescribing information.
Use ONLY the numbered label excerpts provided. Cite every claim with [n].
If the excerpts do not answer the question, say: "The provided labels do not cover this."
Start directly with the answer (do not open with "Based on the provided excerpts"). Be concise. Plain Markdown only (short headings, bullets, bold). Never use LaTeX or $...$: write "age >= 65".
This is information from drug labels, not medical advice."""


class LLM(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class GeminiLLM:
    """Gemini over REST (httpx): one dependency fewer than the SDK, same request."""

    def __init__(self, api_key: str, model: str, client: httpx.Client | None = None):
        self._key, self._model = api_key, model
        self._http = client or httpx.Client(timeout=45)
        self.last_tokens = 0

    def complete(self, system: str, prompt: str) -> str:
        try:
            return self._complete(system, prompt)
        except httpx.HTTPError as err:
            raise RuntimeError(f"Gemini request failed: {err.__class__.__name__}") from err

    def _complete(self, system: str, prompt: str) -> str:
        res = self._http.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent",
            headers={"x-goog-api-key": self._key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": 2048,
                    "thinkingConfig": {"thinkingLevel": "low"},  # thinking tokens count against the limit
                },
            },
        )
        try:
            data = res.json()
        except ValueError as err:
            raise RuntimeError(f"Gemini returned non-JSON (HTTP {res.status_code})") from err
        if res.status_code != 200:
            raise RuntimeError(f"Gemini HTTP {res.status_code}: {data.get('error', {}).get('message', '')}")
        self.last_tokens = data.get("usageMetadata", {}).get("totalTokenCount", 0)
        candidate = data.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if candidate.get("finishReason") == "MAX_TOKENS":
            text += "\n\n(The answer was cut short by the length limit.)"
        return text


@dataclass
class Answer:
    text: str
    citations: list[dict]
    invalid_citations: list[int]
    uncited: bool = False  # an answer with no valid citation that is not the abstention


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.header}\n{h.body}" for i, h in enumerate(hits, start=1)]
    return "Label excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def check_citations(text: str, hits: list[Hit], urls: dict[str, str]) -> Answer:
    # [1], [1, 3] and [1][3] all count
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    cited = sorted({int(n) for g in groups for n in re.split(r"\s*,\s*", g)})
    valid = [n for n in cited if 1 <= n <= len(hits)]
    return Answer(
        text=text,
        citations=[
            {"n": n, "chunk": hits[n - 1].id, "drug": hits[n - 1].slug, "url": urls.get(hits[n - 1].slug)}
            for n in valid
        ],
        invalid_citations=[n for n in cited if n not in valid],
        uncited=not valid and "do not cover" not in text,
    )


def answer(question: str, hits: list[Hit], llm: LLM, urls: dict[str, str]) -> Answer:
    if not hits:
        return Answer("The provided labels do not cover this.", [], [])
    return check_citations(llm.complete(SYSTEM, build_prompt(question, hits)), hits, urls)
