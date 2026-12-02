"""Polite crawler that discovers and downloads The Star's Johor election articles.

Discovery sources (combine any of them via `.env`):
* **Listing / tag pages** (`STAR_LISTING_URLS`): templates that may contain `{page}` for pagination.
* **XML sitemaps** (`STAR_SITEMAP_URLS`): sitemap indexes are followed recursively.
* **Seed file** (`STAR_SEED_URLS_FILE`): one article URL per line. This is the most robust option if listing pages are rendered
  client-side; export URLs from the site search or a news API and drop them here.

Every candidate URL is filtered by the date embedded in The Star's article URLs (`/YYYY/MM/DD/slug`) before any fetch,
then fetched once (cached on disk), extracted, relevance-filtered and de-duplicated.
Respect the publisher's robots.txt and terms of use. The crawler checks robots.txt, rate-limits itself, and identifies
itself with a clear User-Agent.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.robotparser
from datetime import date
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from ..config import Settings
from ..schemas import Article
from .extractor import extract_article
from .relevance import is_relevant

log = logging.getLogger(__name__)

STAR_HOST = "www.thestar.com.my"
# e.g. https://www.thestar.com.my/news/nation/2022/03/12/some-headline-slug
ARTICLE_URL_RE = re.compile(r"^https?://www\.thestar\.com\.my/(?:[a-z0-9\-]+/)+(\d{4})/(\d{2})/(\d{2})/[a-z0-9\-]+/?$", re.I)


def url_date(url: str) -> Optional[date]:
    m = ARTICLE_URL_RE.match(url)
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def normalise_url(url: str) -> str:
    p = urlparse(url)
    return f"https://{p.netloc.lower()}{p.path.rstrip('/')}"


class StarCrawler:
    def __init__(self, settings: Settings, session: Optional[requests.Session] = None):
        self.s = settings
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": settings.user_agent, "Accept-Language": "en"})
        self.cache_dir = settings.raw_html_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.date_from = date.fromisoformat(settings.date_from)
        self.date_to = date.fromisoformat(settings.date_to)
        self._robots: Optional[urllib.robotparser.RobotFileParser] = None
        self._last_fetch = 0.0

    # ------------------------------------------------------------------ fetching
    def allowed(self, url: str) -> bool:
        if self._robots is None:
            self._robots = urllib.robotparser.RobotFileParser(f"https://{STAR_HOST}/robots.txt")
            try:
                self._robots.read()
            except Exception as exc:  # network issue: be conservative but don't crash discovery
                log.warning("Could not read robots.txt (%s); proceeding with rate limiting only", exc)
                return True
        return self._robots.can_fetch(self.s.user_agent, url)

    def fetch(self, url: str, use_cache: bool = True, retries: int = 3) -> Optional[str]:
        cache = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".html")
        if use_cache and cache.exists():
            return cache.read_text(encoding="utf-8", errors="ignore")
        if not self.allowed(url):
            log.info("robots.txt disallows %s", url)
            return None
        for attempt in range(retries):
            wait = self.s.request_delay_s - (time.time() - self._last_fetch)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last_fetch = time.time()
                r = self.session.get(url, timeout=20)
                if r.status_code == 200:
                    if use_cache:
                        cache.write_text(r.text, encoding="utf-8")
                    return r.text
                if r.status_code in (404, 410):
                    return None
                log.warning("HTTP %s for %s", r.status_code, url)
            except requests.RequestException as exc:
                log.warning("Fetch error %s (%s), attempt %d", url, exc, attempt + 1)
            time.sleep(2 ** attempt)
        return None

    # ------------------------------------------------------------------ discovery
    def in_range(self, url: str) -> bool:
        d = url_date(url)
        return d is not None and self.date_from <= d <= self.date_to

    def links_from_listing(self, html: str, base: str) -> set[str]:
        soup = BeautifulSoup(html, "lxml")
        out = set()
        for a in soup.find_all("a", href=True):
            u = normalise_url(urljoin(base, a["href"]))
            if ARTICLE_URL_RE.match(u):
                out.add(u)
        return out

    def discover_listings(self) -> set[str]:
        found: set[str] = set()
        for template in self.s.listing_urls:
            pages = range(1, self.s.max_listing_pages + 1) if "{page}" in template else [None]
            for page in pages:
                url = template.format(page=page) if page else template
                html = self.fetch(url, use_cache=False)
                if not html:
                    break
                new = self.links_from_listing(html, url) - found
                found |= new
                log.info("Listing %s → %d new article links", url, len(new))
                if page and not new:  # pagination exhausted
                    break
        return found

    def discover_sitemaps(self) -> set[str]:
        found, queue, seen = set(), list(self.s.sitemap_urls), set()
        while queue:
            sm = queue.pop()
            if sm in seen:
                continue
            seen.add(sm)
            xml = self.fetch(sm, use_cache=False)
            if not xml:
                continue
            soup = BeautifulSoup(xml, "xml")
            for loc in soup.find_all("loc"):
                u = loc.get_text(strip=True)
                if u.endswith(".xml"):
                    queue.append(u)
                elif ARTICLE_URL_RE.match(u):
                    found.add(normalise_url(u))
        return found

    def discover_seed_file(self) -> set[str]:
        path = Path(self.s.seed_urls_file)
        if not path.exists():
            return set()
        return {normalise_url(line.strip()) for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#") and ARTICLE_URL_RE.match(line.strip())}

    def discover(self) -> list[str]:
        urls = self.discover_seed_file() | self.discover_listings() | self.discover_sitemaps()
        in_range = sorted(u for u in urls if self.in_range(u))
        log.info("Discovered %d article URLs, %d inside %s → %s", len(urls), len(in_range), self.date_from, self.date_to)
        return in_range

    # ------------------------------------------------------------------ end-to-end
    def crawl(self, urls: Optional[Iterable[str]] = None) -> list[Article]:
        urls = list(urls) if urls is not None else self.discover()
        articles, seen_titles = [], set()
        for i, url in enumerate(urls, 1):
            html = self.fetch(url)
            art = extract_article(html, url) if html else None
            if art is None:
                continue
            key = re.sub(r"\W+", " ", art.title.lower()).strip()
            if key in seen_titles:                    # syndicated / re-published duplicates
                continue
            if is_relevant(art):
                seen_titles.add(key)
                articles.append(art)
            if i % 25 == 0:
                log.info("Processed %d/%d URLs, kept %d relevant articles", i, len(urls), len(articles))
        return articles


def save_articles(articles: list[Article], path: Path, append: bool = False) -> int:
    """Write articles as JSONL. With append=True, only URLs not already stored are added (incremental ingestion)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if append and path.exists():
        existing = {json.loads(line)["url"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    new = [a for a in articles if a.url not in existing]
    with path.open("a" if append else "w", encoding="utf-8") as fh:
        for a in new:
            fh.write(json.dumps(a.to_dict(), ensure_ascii=False) + "\n")
    return len(new)


def load_articles(path: Path) -> list[Article]:
    if not path.exists():
        return []
    return [Article.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
