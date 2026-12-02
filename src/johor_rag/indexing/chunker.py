"""Paragraph-aware chunking that preserves article metadata.

* Chunks are built from whole paragraphs (news paragraphs are short, self-contained units), up to ~220 words,
  with ~40 words of overlap carried from the previous chunk so facts that straddle a boundary stay retrievable.
* Each chunk keeps title / publish date / author / section / URL as metadata for citations and filtering.
* The text that gets embedded is prefixed with a short **contextual header** (title, date, section). A paragraph such as
  "He won by 1,200 votes" is meaningless alone; with its headline attached, retrieval quality improves markedly.
"""
from __future__ import annotations

import hashlib
import re

from ..schemas import Article, Chunk


def _words(text: str) -> int:
    return len(text.split())


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Split an over-long paragraph on sentence boundaries."""
    if _words(paragraph) <= limit:
        return [paragraph]
    out, cur = [], []
    for sent in _sentences(paragraph):
        if cur and _words(" ".join(cur + [sent])) > limit:
            out.append(" ".join(cur)); cur = []
        cur.append(sent)
    if cur:
        out.append(" ".join(cur))
    return out


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"”’])\s+", text) if s]


def _tail_overlap(paras: list[str], budget: int) -> list[str]:
    """Trailing whole sentences of the previous chunk, up to `budget` words (at least one sentence)."""
    tail, n = [], 0
    for sent in reversed(_sentences(" ".join(paras))):
        if tail and n + _words(sent) > budget:
            break
        tail.insert(0, sent); n += _words(sent)
    return [" ".join(tail)] if tail else []


def chunk_article(article: Article, target_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    paras = [p for para in article.body for p in _split_long(para, target_words)]
    groups, cur = [], []
    for p in paras:
        if cur and _words(" ".join(cur + [p])) > target_words:
            groups.append(cur)
            cur = _tail_overlap(cur, overlap_words)       # carry trailing sentences as overlap
        cur.append(p)
    if cur:
        groups.append(cur)

    header = f"Title: {article.title}\nPublished: {article.published_date}\nSection: {article.section}\n"
    chunks = []
    for i, g in enumerate(groups):
        text = "\n".join(g)
        cid = hashlib.sha1(f"{article.url}#{i}".encode()).hexdigest()[:16]
        chunks.append(Chunk(chunk_id=cid, article_id=article.article_id, url=article.url, title=article.title,
                            published_at=article.published_at, published_date=article.published_date,
                            author=article.author, section=article.section, position=i,
                            text=text, embed_text=header + text))
    return chunks
