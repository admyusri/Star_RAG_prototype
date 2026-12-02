"""Index persistence plus the two retrieval structures: a dense vector store and a BM25 lexical index.

At prototype scale (hundreds of articles, a few thousand chunks) exact cosine search over an in-memory NumPy matrix
takes about a millisecond, needs no server, and is fully reproducible. The `VectorStore` interface is deliberately tiny
(`add`, `search`) so it can be swapped for Vertex AI Vector Search, AlloyDB/pgvector or BigQuery vector search at
production scale (see docs/ARCHITECTURE.md).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..schemas import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = set("""a an the of in on at to for from by with and or but is are was were be been being it its this that these those
as into over about after before during what which who whom whose when where why how did do does done has have had
will would can could should may might there their they them he she his her i you we our your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class BM25:
    """Okapi BM25 over chunk text. Exact names (seats, candidates, parties) are where lexical search beats embeddings."""

    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl))
            out[i] = s
        return out


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, manifest: dict):
        self.chunks, self.vectors, self.manifest = chunks, vectors.astype(np.float32), manifest
        self.bm25 = BM25([c.title + "\n" + c.text for c in chunks])

    def dense_scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.vectors @ qvec.astype(np.float32)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks += chunks
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)]) if len(self.vectors) else vectors
        self.bm25 = BM25([c.title + "\n" + c.text for c in self.chunks])

    # -------------------------------------------------------------- persistence
    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.vectors)
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self.manifest.update({"n_chunks": len(self.chunks), "n_articles": len({c.url for c in self.chunks}),
                              "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        (index_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2))

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        if not (index_dir / "manifest.json").exists():
            raise FileNotFoundError(f"No index in {index_dir}. Run `python scripts/build_index.py` first.")
        chunks = [Chunk.from_dict(json.loads(l)) for l in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l]
        return cls(chunks, np.load(index_dir / "embeddings.npy"), json.loads((index_dir / "manifest.json").read_text()))
