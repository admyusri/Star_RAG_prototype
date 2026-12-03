"""End-to-end question answering: guardrails → hybrid retrieval → grounded generation → output checks → citations."""
from __future__ import annotations

import logging
import re
from typing import Optional

from ..config import Settings, get_settings
from ..indexing.embeddings import make_embedder
from ..indexing.store import VectorStore
from ..schemas import Answer, Citation, RetrievedChunk
from . import guardrails as G
from .llm import ExtractiveLLM, make_llm
from .retriever import HybridRetriever

log = logging.getLogger(__name__)
# Evidence-gate similarity floor per embedding family (cosine scales differ by model; override with MIN_DENSE_SIMILARITY).
DEFAULT_MIN_DENSE = {"vertex": 0.50, "gemini_api": 0.50, "sentence_transformers": 0.55, "st": 0.55, "local": 0.25}


class RAGPipeline:
    def __init__(self, settings: Optional[Settings] = None, store: Optional[VectorStore] = None, embedder=None, llm=None):
        self.s = settings or get_settings()
        self.store = store or VectorStore.load(self.s.index_dir)
        self.embedder = embedder or make_embedder(self.s, index_dir=self.s.index_dir)
        built_with = self.store.manifest.get("embedder")
        if built_with and built_with != self.embedder.name:
            raise RuntimeError(f"The index in {self.s.index_dir}/ was built with '{built_with}', but the current settings give "
                               f"'{self.embedder.name}'. Vectors from different models can't be compared: rebuild the index "
                               "(python scripts/build_index.py) or point INDEX_DIR at a matching one.")
        self.llm = llm or make_llm(self.s)
        self.fallback = ExtractiveLLM()
        self.retriever = HybridRetriever(self.store, self.embedder, self.s.top_k, self.s.max_chunks_per_article)
        self.min_dense = self.s.min_dense_similarity or DEFAULT_MIN_DENSE.get(self.s.embedding_provider, 0.4)
        self.mode = f"{getattr(self.embedder, 'name', '?')} | {getattr(self.llm, 'name', '?')}"

    def _decline(self, status: str, key: str, log_: list[str], retrieved=None) -> Answer:
        return Answer(status=status, text=G.MESSAGES[key], retrieved=retrieved or [], guardrail_log=log_, mode=self.mode)

    def ask(self, question: str) -> Answer:
        trail: list[str] = []
        q = G.sanitise(question, self.s.max_query_chars)

        # ---- 1-3. input guardrails ------------------------------------------------------------
        d = G.rule_scope(q)
        trail.append(f"scope[rules]: {d.label} ({d.reason})")
        if d.label == "empty":
            return self._decline("refused", "empty", trail)
        if d.label in ("injection", "opinion_seeking"):
            return self._decline("refused", d.label, trail)
        if d.label in ("out_of_scope", "other_election"):
            return self._decline("out_of_scope", d.label, trail)
        if d.label == "unclear":
            try:
                verdict = self.llm.classify_scope(q)
            except Exception as exc:  # classifier outage must not take the service down
                verdict = None
                trail.append(f"scope[llm]: unavailable ({exc.__class__.__name__}), deferring to evidence gate")
            if verdict:
                trail.append(f"scope[llm]: {verdict['label']} ({verdict.get('reason', '')})")
                if verdict["label"] == "opinion_seeking":
                    return self._decline("refused", "opinion_seeking", trail)
                if verdict["label"] in ("other_election", "off_topic"):
                    return self._decline("out_of_scope", "other_election" if verdict["label"] == "other_election" else "out_of_scope", trail)
                d = G.ScopeDecision("in_scope", "LLM classifier", "llm")

        # ---- 4. retrieval + evidence gate --------------------------------------------------------
        retrieved = self.retriever.retrieve(q)
        ok, why = G.evidence_gate(q, retrieved, self.min_dense, d.label)
        trail.append(f"evidence gate: {'pass' if ok else 'fail'} ({why})")
        if not ok:
            return self._decline("no_context", "no_context", trail, retrieved)

        passages = [{"ref": i + 1, "title": r.chunk.title, "date": r.chunk.published_date, "section": r.chunk.section,
                     "text": r.chunk.text} for i, r in enumerate(retrieved)]

        # ---- 5-7. grounded generation + output checks (one repair attempt, then safe fallback) ---------------
        result, problems = None, []
        for attempt in range(2 if getattr(self.llm, "generative", False) else 1):
            try:
                result = self.llm.answer(q, passages, feedback="; ".join(problems))
            except ValueError as exc:                     # badly formatted output (common with small open models): repair
                problems = [f"your output was not valid JSON with keys answerable, answer, cited_passages ({exc})"]
                trail.append(f"output checks (attempt {attempt + 1}): {problems}")
                result = None
                continue
            except Exception as exc:                      # API/model outage: go straight to the extractive fallback
                trail.append(f"generation error: {exc.__class__.__name__}: {str(exc)[:200]}")
                result = None
                break
            if not result.get("answerable"):
                trail.append("model: passages do not answer the question")
                return self._decline("no_context", "no_context", trail, retrieved)
            problems = (G.check_citations(result["answer"], len(passages)) + G.check_numbers(result["answer"], passages)
                        + G.check_neutrality(result["answer"]))
            trail.append(f"output checks (attempt {attempt + 1}): {'pass' if not problems else problems}")
            if not problems:
                break
        if result is None or problems:
            result = self.fallback.answer(q, passages)
            trail.append("fell back to extractive answer (always copied from sources)")
            if not result.get("answerable"):
                return self._decline("no_context", "no_context", trail, retrieved)

        text, citations = self._renumber(result["answer"], retrieved)
        return Answer(status="answered", text=text, citations=citations, retrieved=retrieved, guardrail_log=trail, mode=self.mode)

    @staticmethod
    def _renumber(answer: str, retrieved: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        """Map passage numbers to one citation per source article, numbered in order of first use."""
        url_ref: dict[str, int] = {}
        citations: list[Citation] = []

        def repl(m: re.Match) -> str:
            i = int(m.group(1)) - 1
            if not 0 <= i < len(retrieved):
                return ""
            c = retrieved[i].chunk
            if c.url not in url_ref:
                url_ref[c.url] = len(url_ref) + 1
                citations.append(Citation(ref=url_ref[c.url], title=c.title, published_date=c.published_date, url=c.url,
                                          section=c.section, author=c.author))
            return f"[{url_ref[c.url]}]"

        text = G.CITE_RE.sub(repl, answer)
        text = re.sub(r"(\[\d+\])(\1)+", r"\1", text)          # collapse "[1][1]"
        return text.strip(), citations
