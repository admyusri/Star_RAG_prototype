"""Hybrid search: dense vectors + BM25, fused with Reciprocal Rank Fusion (RRF). Combines vector and keyword rankings, keeping at most 2 chunks per article

Dense retrieval captures meaning ("key issues raised in the campaign" ≈ "cost of living, flood mitigation") while BM25 nails exact
names ("Pulai", a candidate's name, "Undi18") that embeddings can blur. RRF combines the two rankings without needing to
calibrate their score scales. A per-article cap keeps one long article from crowding out other sources.
"""
from __future__ import annotations

import numpy as np

from ..indexing.store import VectorStore
from ..schemas import RetrievedChunk


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder, top_k: int = 6, max_per_article: int = 2, rrf_k: int = 60, depth: int = 50):
        self.store, self.embedder = store, embedder
        self.top_k, self.max_per_article, self.rrf_k, self.depth = top_k, max_per_article, rrf_k, depth

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not self.store.chunks:
            return []
        dense = self.store.dense_scores(self.embedder.embed_query(query))
        lex = self.store.bm25.scores(query)
        fused = np.zeros(len(dense))
        for scores, only_positive in ((dense, False), (lex, True)):
            order = np.argsort(-scores)[: self.depth]
            for rank, i in enumerate(order):
                if only_positive and scores[i] <= 0:
                    break
                fused[i] += 1.0 / (self.rrf_k + rank + 1)
        out, per_article = [], {}
        for i in np.argsort(-fused):
            if fused[i] <= 0:
                break
            c = self.store.chunks[i]
            if per_article.get(c.url, 0) >= self.max_per_article:
                continue
            per_article[c.url] = per_article.get(c.url, 0) + 1
            out.append(RetrievedChunk(chunk=c, score=float(fused[i]), dense_similarity=float(dense[i]), lexical_score=float(lex[i])))
            if len(out) == (top_k or self.top_k):
                break
        return out
