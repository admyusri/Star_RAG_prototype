import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIX = ROOT / "tests" / "fixtures"


@pytest.fixture()
def offline_env(tmp_path, monkeypatch):
    """Fully offline configuration: local LSA embeddings + extractive answers, index in a temp dir."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    return tmp_path


@pytest.fixture()
def built_pipeline(offline_env):
    from johor_rag.config import get_settings
    from johor_rag.indexing.chunker import chunk_article
    from johor_rag.indexing.embeddings import make_embedder
    from johor_rag.indexing.store import VectorStore
    from johor_rag.ingestion.crawler import load_articles
    from johor_rag.rag.pipeline import RAGPipeline

    s = get_settings()
    chunks = [c for a in load_articles(FIX / "sample_articles.jsonl") for c in chunk_article(a, 60, 15)]
    emb = make_embedder(s, corpus=[c.embed_text for c in chunks], index_dir=s.index_dir)
    VectorStore(chunks, emb.embed_documents([c.embed_text for c in chunks]), {"embedder": emb.name}).save(s.index_dir)
    return RAGPipeline(s)
