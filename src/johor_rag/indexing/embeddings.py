"""Embedding backends behind one small interface (`embed_documents`, `embed_query`, `name`).

* `VertexEmbedder`: Vertex AI text embeddings (production target; needs GCP billing).
* `GeminiAPIEmbedder`: the same family of Google embedding models via a free Google AI Studio API key.
* `SentenceTransformerEmbedder`: an open-source model (default BAAI/bge-small-en-v1.5) that runs free inside Colab or locally.
* `LocalEmbedder`: TF-IDF → truncated SVD (LSA). No downloads at all; for tests and fully offline demos only.

The two Google backends use asymmetric task types (RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions); bge uses an
instruction prefix on queries for the same purpose. Every backend returns L2-normalised float32 vectors, so cosine = dot product.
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


class _GoogleEmbedder:
    """Shared logic for Google embedding models (Vertex AI or Gemini API)."""

    def __init__(self, client, model: str, dim: int, batch: int, name: str):
        from google.genai import types
        self._types, self.client, self.model, self.dim, self.batch, self.name = types, client, model, dim, max(1, batch), name

    def _embed(self, texts: list[str], task: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            batch = texts[i:i + self.batch]
            for attempt in range(6):
                try:
                    resp = self.client.models.embed_content(
                        model=self.model, contents=batch,
                        config=self._types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim))
                    out.extend(e.values for e in resp.embeddings)
                    break
                except Exception as exc:  # quota (free-tier rate limits) / transient errors → exponential backoff
                    if attempt == 5:
                        raise
                    wait = min(60, 4 * 2 ** attempt)
                    log.warning("Embedding retry %d in %ds (%s)", attempt + 1, wait, str(exc)[:120])
                    time.sleep(wait)
        return _normalise(np.array(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class VertexEmbedder(_GoogleEmbedder):
    def __init__(self, settings: Settings):
        settings.require_gcp()
        from google import genai
        client = genai.Client(vertexai=True, project=settings.gcp_project, location=settings.gcp_location)
        super().__init__(client, settings.embedding_model, settings.embedding_dim, settings.embedding_batch_size,
                         f"vertex:{settings.embedding_model}:{settings.embedding_dim}")


class GeminiAPIEmbedder(_GoogleEmbedder):
    def __init__(self, settings: Settings):
        key = settings.require_gemini_key()
        from google import genai
        client = genai.Client(api_key=key)
        super().__init__(client, settings.gemini_api_embedding_model, settings.embedding_dim, settings.embedding_batch_size,
                         f"gemini-api:{settings.gemini_api_embedding_model}:{settings.embedding_dim}")


_ST_CACHE: dict = {}


class SentenceTransformerEmbedder:
    """Open-source embeddings via sentence-transformers. Runs on Colab's free GPU or on CPU (bge-small is ~130 MB)."""

    def __init__(self, settings: Settings):
        from sentence_transformers import SentenceTransformer
        name = settings.st_model
        if name not in _ST_CACHE:                  # load once per process (re-running a notebook cell stays fast)
            _ST_CACHE[name] = SentenceTransformer(name)
        self.model = _ST_CACHE[name]
        prefix = settings.st_query_prefix
        self.query_prefix = prefix + " " if prefix and not prefix.endswith(" ") else prefix
        self.name = f"st:{name}"

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=len(texts) > 200)
        return np.asarray(vecs, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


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
    p = settings.embedding_provider
    if p == "vertex":
        return VertexEmbedder(settings)
    if p == "gemini_api":
        return GeminiAPIEmbedder(settings)
    if p in ("sentence_transformers", "st"):
        return SentenceTransformerEmbedder(settings)
    if p == "local":
        path = (index_dir or settings.index_dir) / "local_embedder.pkl"
        if corpus is not None:
            emb = LocalEmbedder().fit(corpus)
            path.parent.mkdir(parents=True, exist_ok=True)
            emb.save(path)
            return emb
        if not path.exists():
            raise FileNotFoundError(f"No offline (TF-IDF/LSA) index in {path.parent}/. Build one with "
                                    "EMBEDDING_PROVIDER=local python scripts/build_index.py, or point INDEX_DIR at it.")
        return LocalEmbedder.load(path)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {p!r}. Use vertex | gemini_api | sentence_transformers | local.")
