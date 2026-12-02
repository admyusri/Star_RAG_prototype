"""Crawl The Star → extract → relevance-filter → data/articles.jsonl

    python scripts/ingest.py                       # discover from .env sources (seed file, listing pages, sitemaps)
    python scripts/ingest.py --append              # incremental: only add URLs not already stored (election night)
"""
import argparse
import logging

import _path  # noqa: F401
from johor_rag.config import get_settings
from johor_rag.ingestion.crawler import StarCrawler, save_articles

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--append", action="store_true", help="add only new articles to the existing JSONL")
    ap.add_argument("--limit", type=int, default=0, help="process at most N discovered URLs (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = get_settings()
    crawler = StarCrawler(s)
    urls = crawler.discover()
    if args.limit:
        urls = urls[: args.limit]
    articles = crawler.crawl(urls)
    n = save_articles(articles, s.articles_path, append=args.append)
    print(f"Kept {len(articles)} relevant Johor-election articles from {len(urls)} URLs; wrote {n} new → {s.articles_path}")
