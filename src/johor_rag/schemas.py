"""Plain dataclasses shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Article:
    url: str
    title: str
    published_at: str                 # ISO-8601 string (kept as text so JSONL round-trips losslessly)
    author: str
    section: str
    body: list[str]                   # cleaned paragraphs, in order
    updated_at: Optional[str] = None
    summary: Optional[str] = None
    source: str = "The Star"
    relevance_score: float = 0.0

    @property
    def article_id(self) -> str:
        return self.url.rstrip("/").split("/")[-1][:120]

    @property
    def published_date(self) -> str:
        """Human-readable date used in citations, e.g. '12 Mar 2022'."""
        try:
            return datetime.fromisoformat(self.published_at.replace("Z", "+00:00")).strftime("%d %b %Y")
        except ValueError:
            return self.published_at[:10]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Article":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Chunk:
    chunk_id: str
    article_id: str
    url: str
    title: str
    published_at: str
    published_date: str
    author: str
    section: str
    position: int                     # chunk order within the article
    text: str                         # what the reader sees and the LLM quotes from
    embed_text: str                   # text + contextual header (title/date/section): what is embedded

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                      # fused (RRF) score
    dense_similarity: float
    lexical_score: float


@dataclass
class Citation:
    ref: int
    title: str
    published_date: str
    url: str
    section: str = ""
    author: str = ""

    def format(self) -> str:
        return f"[{self.ref}] {self.title} — The Star, {self.published_date}"


@dataclass
class Answer:
    status: str                       # answered | out_of_scope | no_context | refused | error
    text: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    guardrail_log: list[str] = field(default_factory=list)
    mode: str = ""                    # which LLM/embedding backend produced it
