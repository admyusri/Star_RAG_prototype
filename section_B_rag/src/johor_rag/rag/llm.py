"""Generation backends.

* `GeminiLLM`: Gemini on Vertex AI with JSON-schema-constrained output (low temperature for factual QA).
* `ExtractiveLLM`: no-network fallback that answers by selecting the most relevant sentences from retrieved passages and
  citing them. It cannot hallucinate (every sentence is copied from a source), which makes it ideal for tests and
  offline demos, and a safe fallback when the generative answer fails a guardrail.
"""
from __future__ import annotations

import json
import logging
import re

from ..config import Settings
from ..indexing.store import tokenize
from .prompts import ANSWER_SCHEMA, ANSWER_SYSTEM, ANSWER_USER, SCOPE_SCHEMA, SCOPE_SYSTEM

log = logging.getLogger(__name__)


def format_passages(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p['ref']}] {p['title']} (The Star, {p['date']}, {p['section']})\n{p['text']}" for p in passages)


class GeminiLLM:
    generative = True

    def __init__(self, settings: Settings):
        settings.require_gcp()
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(vertexai=True, project=settings.gcp_project, location=settings.gcp_location)
        self.model = settings.gemini_model
        self.name = f"vertex:{self.model}"

    def _json(self, system: str, prompt: str, schema: dict, temperature: float = 0.1) -> dict:
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=self.types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                                    response_mime_type="application/json", response_json_schema=schema,
                                                    max_output_tokens=1024))
        return json.loads(resp.text)

    def classify_scope(self, question: str) -> dict:
        return self._json(SCOPE_SYSTEM, f"Question: {question}", SCOPE_SCHEMA, temperature=0.0)

    def answer(self, question: str, passages: list[dict], feedback: str = "") -> dict:
        prompt = ANSWER_USER.format(question=question, passages=format_passages(passages))
        if feedback:
            prompt += f"\n\nYour previous answer failed validation: {feedback}\nFix it, following every rule."
        return self._json(ANSWER_SYSTEM, prompt, ANSWER_SCHEMA)


class ExtractiveLLM:
    generative = False
    name = "extractive"

    def classify_scope(self, question: str) -> None:
        return None  # no classifier offline; rules + retrieval gate decide

    @staticmethod
    def _stem(t: str) -> str:
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                t = t[: -len(suf)]
                break
        return t[:-1] if t.endswith("e") and len(t) > 4 else t

    def answer(self, question: str, passages: list[dict], feedback: str = "", max_sentences: int = 3) -> dict:
        from .guardrails import GENERIC_TERMS
        stem = self._stem
        q_all = {stem(t) for t in tokenize(question)}
        q_spec = {stem(t) for t in tokenize(question) if t not in GENERIC_TERMS} or q_all
        need = max(1, round(0.6 * len(q_spec)))            # a sentence must cover most of the *specific* terms
        sents = [(p["ref"], pos, s.strip()) for p in passages for pos, s in enumerate(re.split(r"(?<=[.!?])\s+", p["text"]))]
        df = {}
        for _, _, s in sents:
            for t in {stem(x) for x in tokenize(s)}:
                df[t] = df.get(t, 0) + 1
        scored = []
        for ref, pos, s in sents:
            toks = {stem(x) for x in tokenize(s)}
            if len(s.split()) < 6 or len(q_spec & toks) < need:
                continue
            idf = sum(1.0 / df[t] for t in q_all & toks)          # rare shared terms count more than "johor"/"election"
            scored.append((idf, -ref, -pos, s, ref))
        scored.sort(reverse=True)
        picked = []
        for _, _, _, s, ref in scored[:max_sentences]:
            if s not in {x for x, _ in picked}:
                picked.append((s, ref))
        if not picked:
            return {"answerable": False, "answer": "", "cited_passages": []}
        text = " ".join(f"{s.rstrip()} [{r}]" for s, r in picked)
        return {"answerable": True, "answer": "From The Star's coverage: " + text, "cited_passages": sorted({r for _, r in picked})}


def make_llm(settings: Settings):
    return GeminiLLM(settings) if settings.llm_provider == "vertex" else ExtractiveLLM()
