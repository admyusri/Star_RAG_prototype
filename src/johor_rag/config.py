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
    # --- Model providers ---------------------------------------------------------------
    # LLM_PROVIDER:       vertex (paid) | gemini_api (free tier, API key) | hf_local (open model, free) | extractive (no LLM)
    # EMBEDDING_PROVIDER: vertex (paid) | gemini_api (free tier) | sentence_transformers (open model, free) | local (TF-IDF/LSA)
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "vertex"))
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "vertex"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))

    # --- Google Cloud / Vertex AI (paid; needs billing) -------------------------------------
    gcp_project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT"))
    gcp_location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "asia-southeast1"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-005"))
    embedding_dim: int = field(default_factory=lambda: int(_env("EMBEDDING_DIM", "768")))
    embedding_batch_size: int = field(default_factory=lambda: int(_env("EMBEDDING_BATCH_SIZE", "50")))

    # --- Gemini API via Google AI Studio (free tier; no billing) ----------------------------
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY"))
    gemini_api_embedding_model: str = field(default_factory=lambda: _env("GEMINI_API_EMBEDDING_MODEL", "gemini-embedding-001"))

    # --- Open-source models (free; run inside Colab or locally) -----------------------------
    st_model: str = field(default_factory=lambda: _env("ST_MODEL", "BAAI/bge-small-en-v1.5"))
    st_query_prefix: str = field(default_factory=lambda: _env(
        "ST_QUERY_PREFIX", "Represent this sentence for searching relevant passages:"))   # bge's recommended query instruction
    hf_model: str = field(default_factory=lambda: _env("HF_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    hf_max_new_tokens: int = field(default_factory=lambda: int(_env("HF_MAX_NEW_TOKENS", "400")))
    # Running an LLM without a GPU needs ~4 bytes/parameter of RAM (a 3B model ≈ 12 GB, all of free Colab's RAM), so CPU
    # loading is refused unless explicitly allowed; when allowed, bfloat16 halves the memory.
    hf_allow_cpu: bool = field(default_factory=lambda: _env("HF_ALLOW_CPU", "false").lower() in ("1", "true", "yes"))

    # --- Paths ---------------------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "data")))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", "index")))

    # --- Crawler -------------------------------------------------------------------------
    listing_urls: list[str] = field(default_factory=lambda: _list("STAR_LISTING_URLS"))
    seed_urls_file: str = field(default_factory=lambda: _env("STAR_SEED_URLS_FILE", "data/seed_urls.txt"))
    sitemap_urls: list[str] = field(default_factory=lambda: _list("STAR_SITEMAP_URLS"))
    date_from: str = field(default_factory=lambda: _env("ELECTION_DATE_FROM", "2026-05-01"))
    date_to: str = field(default_factory=lambda: _env("ELECTION_DATE_TO", "2026-08-31"))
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
                "EMBEDDING_PROVIDER=sentence_transformers with LLM_PROVIDER=gemini_api or hf_local (free).")

    def require_gemini_key(self) -> str:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Create a free key at https://aistudio.google.com (Get API key; no billing "
                "needed) and set it as an environment variable, or as a Colab Secret named GEMINI_API_KEY.")
        return self.gemini_api_key


def get_settings() -> Settings:
    return Settings()
