"""Central, environment-driven configuration. Every setting can be overridden in `.env`."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _list(name: str, default: str = "") -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    # --- Google Cloud / Vertex AI ---------------------------------------------------------
    gcp_project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT"))
    gcp_location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "asia-southeast1"))
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "vertex"))              # vertex | extractive
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "vertex"))  # vertex | local
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-005"))
    embedding_dim: int = field(default_factory=lambda: int(_env("EMBEDDING_DIM", "768")))
    embedding_batch_size: int = field(default_factory=lambda: int(_env("EMBEDDING_BATCH_SIZE", "50")))

    # --- Paths ---------------------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", "index")))

    # --- Crawler -------------------------------------------------------------------------
    listing_urls: list[str] = field(default_factory=lambda: _list("STAR_LISTING_URLS"))
    seed_urls_file: str = field(default_factory=lambda: _env("STAR_SEED_URLS_FILE", "data/seed_urls.txt"))
    sitemap_urls: list[str] = field(default_factory=lambda: _list("STAR_SITEMAP_URLS"))
    date_from: str = field(default_factory=lambda: _env("ELECTION_DATE_FROM", "2022-01-01"))
    date_to: str = field(default_factory=lambda: _env("ELECTION_DATE_TO", "2022-04-30"))
    max_listing_pages: int = field(default_factory=lambda: int(_env("MAX_LISTING_PAGES", "30")))
    request_delay_s: float = field(default_factory=lambda: float(_env("CRAWL_DELAY_SECONDS", "1.5")))
    user_agent: str = field(default_factory=lambda: _env(
        "CRAWL_USER_AGENT", "JohorElectionRAG-Prototype/0.1 (research assessment; contact: you@example.com)"))

    # --- Chunking / retrieval / guardrails -------------------------------------------------
    chunk_target_words: int = field(default_factory=lambda: int(_env("CHUNK_TARGET_WORDS", "220")))
    chunk_overlap_words: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP_WORDS", "40")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    max_chunks_per_article: int = field(default_factory=lambda: int(_env("MAX_CHUNKS_PER_ARTICLE", "2")))
    min_dense_similarity: float = field(default_factory=lambda: float(_env("MIN_DENSE_SIMILARITY", "0") or 0))  # 0 → provider default
    max_query_chars: int = field(default_factory=lambda: int(_env("MAX_QUERY_CHARS", "500")))

    @property
    def articles_path(self) -> Path:
        return self.data_dir / "articles.jsonl"

    @property
    def raw_html_dir(self) -> Path:
        return self.data_dir / "raw_html"

    def require_gcp(self) -> None:
        if not self.gcp_project:
            raise RuntimeError(
                "GOOGLE_CLOUD_PROJECT is not set. Copy .env.example to .env and fill it in, then run "
                "`gcloud auth application-default login`. Or run fully offline with "
                "EMBEDDING_PROVIDER=local and LLM_PROVIDER=extractive.")


def get_settings() -> Settings:
    return Settings()
