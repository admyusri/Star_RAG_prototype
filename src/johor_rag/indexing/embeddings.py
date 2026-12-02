"""Embedding backends behind one small interface.

* `VertexEmbedder` (default): Vertex AI text embeddings via the `google-genai` SDK, with asymmetric task types
  (RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions).
* `LocalEmbedder`: an offline fallback (TF-IDF → truncated SVD = dense LSA vectors) so the full pipeline, tests and a demo
  run with no cloud credentials. It is lower quality and meant for development only.
"""
from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import Settings

log = logging.getLogger(__name__)


def _normalise(m: np.ndarray) -> np.ndarray:
    return (m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


class Embedder(Protocol):
    name: str
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class VertexEmbedder:
    def __init__(self, settings: Settings):
        settings.require_gcp()
        from google import genai
        from google.genai import types
        self._types = types
        self.client = genai.Client(vertexai=True, project=settings.gcp_project, location=settings.gcp_location)
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.batch = max(1, settings.embedding_batch_size)
        self.name = f"vertex:{self.model}:{self.dim}"

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            batch = texts[i:i + self.batch]
            for attempt in range(5):
                try:
                    resp = self.client.models.embed_content(
                        model=self.model, contents=batch,
                        config=self._types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim))
                    out.extend(e.values for e in resp.embeddings)
                    break
                except Exception as exc:  # quota / transient errors → exponential backoff
                    if attempt == 4:
                        raise
                    log.warning("Embedding retry %d (%s)", attempt + 1, exc)
                    time.sleep(2 ** attempt)
        return _normalise(np.array(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class LocalEmbedder:
    """Offline LSA embedder: fit on the corpus at index time, persisted next to the index."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vectorizer = None
        self.svd = None
        self.name = f"local:tfidf-lsa:{dim}"

    def fit(self, texts: list[str]) -> "LocalEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")
        X = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42).fit(X)
        self.dim = k
        self.name = f"local:tfidf-lsa:{k}"
        return self

    def _transform(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.svd.transform(self.vectorizer.transform(texts)))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._transform(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._transform([text])[0]

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "LocalEmbedder":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def make_embedder(settings: Settings, corpus: list[str] | None = None, index_dir: Path | None = None) -> Embedder:
    """Build (with corpus) or load (with index_dir) the configured embedder."""
    if settings.embedding_provider == "vertex":
        return VertexEmbedder(settings)
    path = (index_dir or settings.index_dir) / "local_embedder.pkl"
    if corpus is not None:
        emb = LocalEmbedder().fit(corpus)
        path.parent.mkdir(parents=True, exist_ok=True)
        emb.save(path)
        return emb
    return LocalEmbedder.load(path)
