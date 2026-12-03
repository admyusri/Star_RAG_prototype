"""Chunk articles and build the vector + BM25 index.

    python scripts/build_index.py                                   # full rebuild from data/articles.jsonl
    python scripts/build_index.py --incremental                     # embed only articles not yet indexed
    python scripts/build_index.py --articles tests/fixtures/sample_articles.jsonl   # offline demo on synthetic fixtures
"""
import argparse
import logging
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from johor_rag.config import get_settings
from johor_rag.indexing.chunker import chunk_article
from johor_rag.indexing.embeddings import make_embedder
from johor_rag.indexing.store import VectorStore
from johor_rag.ingestion.crawler import load_articles


def build(articles_path: Path, incremental: bool = False) -> VectorStore:
    s = get_settings()
    articles = load_articles(articles_path)
    if not articles:
        raise SystemExit(f"No articles in {articles_path}. Run scripts/ingest.py first (or pass --articles).")
    chunks = [c for a in articles for c in chunk_article(a, s.chunk_target_words, s.chunk_overlap_words)]

    store = None
    if incremental and s.embedding_provider != "local" and (s.index_dir / "manifest.json").exists():
        store, emb = VectorStore.load(s.index_dir), make_embedder(s)
        if store.manifest.get("embedder") != emb.name:       # different model → vectors incompatible → full rebuild
            print(f"Index was built with {store.manifest.get('embedder')}, now {emb.name}: rebuilding from scratch")
            store = None
    if store is not None:
        known = {c.chunk_id for c in store.chunks}
        new = [c for c in chunks if c.chunk_id not in known]
        if new:
            store.add(new, emb.embed_documents([c.embed_text for c in new]))
        print(f"Incremental update: +{len(new)} chunks")
    else:  # full rebuild (the local LSA embedder must be re-fitted on the whole corpus anyway)
        emb = make_embedder(s, corpus=[c.embed_text for c in chunks], index_dir=s.index_dir)
        vecs = emb.embed_documents([c.embed_text for c in chunks])
        store = VectorStore(chunks, vecs, {"embedder": emb.name, "source": str(articles_path)})
    store.save(s.index_dir)
    print(f"Index: {store.manifest['n_articles']} articles, {store.manifest['n_chunks']} chunks, "
          f"dim={store.vectors.shape[1]}, embedder={store.manifest['embedder']} → {s.index_dir}/")
    return store


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--articles", type=Path, default=None)
    ap.add_argument("--incremental", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    build(args.articles or get_settings().articles_path, args.incremental)
