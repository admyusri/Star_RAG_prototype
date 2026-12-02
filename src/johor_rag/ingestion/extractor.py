"""Turn a raw article HTML page into a clean `Article` with metadata (title, publish date, author, section).

Strategy, from most to least reliable:
1. schema.org JSON-LD (`NewsArticle`), which news sites publish for search engines and which changes rarely.
2. OpenGraph / article meta tags.
3. Visible-page selectors for the body text (several candidates, so a CSS redesign degrades gracefully).
4. `trafilatura` generic main-text extraction as the last resort (optional dependency).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from ..schemas import Article

log = logging.getLogger(__name__)

BODY_SELECTORS = ["#story-body p", "div.story-body p", "[itemprop='articleBody'] p", "div.article-body p", "article p"]
BOILERPLATE = re.compile(
    r"^(related (stories|articles)|also read|read more|follow us|click here|subscribe|download the star|"
    r"thank you for your report|©|copyright|tags?:|you might also like|advertisement)", re.IGNORECASE)
TITLE_SUFFIX = re.compile(r"\s*[|\-–]\s*The Star( Online)?\s*$", re.IGNORECASE)
NEWS_TYPES = {"NewsArticle", "Article", "ReportageNewsArticle", "AnalysisNewsArticle", "OpinionNewsArticle"}


def _iter_jsonld(soup: BeautifulSoup):
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = tag.string or tag.get_text() or ""
        try:
            data = json.loads(raw, strict=False)
        except json.JSONDecodeError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if "@graph" in node:
                    stack.extend(node["@graph"])
                yield node
            elif isinstance(node, list):
                stack.extend(node)


def _news_jsonld(soup: BeautifulSoup) -> dict:
    for node in _iter_jsonld(soup):
        types = node.get("@type")
        types = set(types) if isinstance(types, list) else {types}
        if types & NEWS_TYPES:
            return node
    return {}


def _meta(soup: BeautifulSoup, *keys: str) -> Optional[str]:
    for k in keys:
        tag = soup.find("meta", attrs={"property": k}) or soup.find("meta", attrs={"name": k})
        if tag and tag.get("content"):
            return tag["content"].strip()
    return None


def _author_name(value: Any) -> Optional[str]:
    if not value:
        return None
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return (value.get("name") or "").strip() or None
    if isinstance(value, list):
        names = [_author_name(v) for v in value]
        return ", ".join(n for n in names if n) or None
    return None


def _clean_paragraph(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _body_paragraphs(soup: BeautifulSoup, html: str) -> list[str]:
    for sel in BODY_SELECTORS:
        paras = [_clean_paragraph(p.get_text(" ")) for p in soup.select(sel)]
        paras = [p for p in paras if p and not BOILERPLATE.match(p) and (len(p) >= 40 or p.endswith((".", "?", "!", '"', "”")))]
        if len(paras) >= 2:
            return paras
    try:  # generic fallback
        import trafilatura
        text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
        return [_clean_paragraph(p) for p in text.split("\n") if len(_clean_paragraph(p)) >= 40]
    except ImportError:
        return []


def _section_from_url(url: str) -> str:
    # e.g. /news/nation/2022/03/12/slug → "news/nation"
    parts = [p for p in urlparse(url).path.split("/") if p]
    out = []
    for p in parts:
        if re.fullmatch(r"\d{4}", p):
            break
        out.append(p)
    return "/".join(out)


def extract_article(html: str, url: str) -> Optional[Article]:
    """Parse one article page. Returns None if the page lacks a title, date or body (e.g. a listing or video page)."""
    soup = BeautifulSoup(html, "lxml")
    ld = _news_jsonld(soup)

    title = ld.get("headline") or _meta(soup, "og:title", "twitter:title") or (soup.h1.get_text(" ") if soup.h1 else "")
    title = TITLE_SUFFIX.sub("", _clean_paragraph(title or ""))
    published = ld.get("datePublished") or _meta(soup, "article:published_time", "content_publish_date", "date", "pubdate")
    updated = ld.get("dateModified") or _meta(soup, "article:modified_time")
    author = _author_name(ld.get("author")) or _meta(soup, "author", "content_author", "article:author") or "The Star"
    section = ld.get("articleSection") or _meta(soup, "article:section", "content_category") or _section_from_url(url)
    if isinstance(section, list):
        section = ", ".join(section)
    summary = ld.get("description") or _meta(soup, "og:description", "description")
    body = _body_paragraphs(soup, html)

    if not (title and published and body):
        log.debug("Skipping %s (title=%s, date=%s, paragraphs=%d)", url, bool(title), bool(published), len(body))
        return None
    return Article(url=url, title=title, published_at=published, updated_at=updated, author=author,
                   section=str(section), body=body, summary=summary)
