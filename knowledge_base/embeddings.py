"""Embedding backends behind one small interface.

    class Embedder(Protocol):
        name: str                                   # identity stored with the index
        dim: int
        def embed_documents(self, texts) -> np.ndarray   # (n, dim) float32
        def embed_queries(self, texts)   -> np.ndarray   # (n, dim) float32

Backends
    SentenceTransformerEmbedder  local pretrained model (default; needs
                                 `pip install sentence-transformers`, runs on PyTorch,
                                 no API key, no rate limits).
    GeminiEmbedder               Gemini embedding API (uses the key the team already has).
    HashingEmbedder              deterministic feature hashing. NOT a pretrained model:
                                 it exists for unit tests and offline development and is
                                 only used when asked for explicitly.

`build_embedder()` picks one from the environment (see `.env.example`):
    EMBEDDING_BACKEND = auto | sentence-transformers | gemini | hashing   (default auto)
    EMBEDDING_MODEL   = sentence-transformers model name (default all-MiniLM-L6-v2)
    GEMINI_EMBEDDING_MODEL / GEMINI_EMBEDDING_DIM / GEMINI_EMBEDDING_BATCH

`name` is saved in the index manifest. If the embedder changes later, the index
reports `needs_rebuild` instead of silently mixing incompatible vectors.
"""
from __future__ import annotations

import importlib.util
import os
import threading
import time
import zlib
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from knowledge_base.text_utils import analyze

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_DIM = 768


class EmbedderError(RuntimeError):
    """Embedding failed (network, quota, bad output...)."""


class EmbedderUnavailable(EmbedderError):
    """No usable embedding backend (missing package or API key)."""


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def _load_env() -> None:
    """Reuse the team's .env loader so the Gemini key is found the same way."""
    try:
        from core.llm import _load_dotenv
        _load_dotenv()
    except Exception:
        pass


# ------------------------------------------------------------ local pretrained

class SentenceTransformerEmbedder:
    """Local pretrained embedding model (sentence-transformers on PyTorch).

    The model is loaded lazily on first use, so creating the object is instant.
    For multilingual use (e.g. Arabic questions over English documents) set
    EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 and
    rebuild the index. E5-family models get their "query: "/"passage: " prefixes
    automatically.
    """

    def __init__(self, model_name: str | None = None, batch_size: int = 32,
                 device: str | None = None, query_prefix: str | None = None,
                 document_prefix: str | None = None):
        if importlib.util.find_spec("sentence_transformers") is None:
            raise EmbedderUnavailable(
                "sentence-transformers is not installed: pip install sentence-transformers")
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL") or DEFAULT_ST_MODEL
        self.name = self.model_name
        self.batch_size = batch_size
        self.device = device
        is_e5 = "e5" in self.model_name.lower()
        self.query_prefix = query_prefix if query_prefix is not None else ("query: " if is_e5 else "")
        self.document_prefix = (document_prefix if document_prefix is not None
                                else ("passage: " if is_e5 else ""))
        self._model = None
        self._dim: int | None = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        self._model = SentenceTransformer(self.model_name, device=self.device)
                    except Exception as e:
                        raise EmbedderUnavailable(
                            f"Could not load embedding model {self.model_name!r}: {e}") from e
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self._ensure_model().get_sentence_embedding_dimension())
        return self._dim

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_model()
        try:
            with self._lock:
                out = model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                   convert_to_numpy=True, normalize_embeddings=False,
                                   show_progress_bar=False)
        except Exception as e:
            raise EmbedderError(f"Embedding failed: {e}") from e
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts), self.document_prefix)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts), self.query_prefix)


# --------------------------------------------------------------------- Gemini

class GeminiEmbedder:
    """Gemini embedding API. Documents and queries use different task types, which
    the API is designed for. Vectors are truncated to `dim` (768 by default) to
    keep the local index small; cosine similarity normalises them anyway."""

    def __init__(self, model: str | None = None, dim: int | None = None,
                 api_key: str | None = None, batch_size: int | None = None,
                 max_retries: int = 3):
        _load_env()
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise EmbedderUnavailable("google-genai is not installed: pip install google-genai") from e
        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EmbedderUnavailable("No API key: set GEMINI_API_KEY in your environment or .env file")

        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL") or DEFAULT_GEMINI_MODEL
        self.dim = int(dim or os.getenv("GEMINI_EMBEDDING_DIM") or DEFAULT_GEMINI_DIM)
        self.batch_size = int(batch_size or os.getenv("GEMINI_EMBEDDING_BATCH") or 50)
        self.max_retries = max_retries
        self.name = f"gemini/{self.model}@{self.dim}"
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        config = self._types.EmbedContentConfig(task_type=task_type,
                                                output_dimensionality=self.dim)
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=batch, config=config)
                vectors = [list(e.values) for e in (response.embeddings or [])]
                break
            except Exception as e:                      # rate limit / network
                last = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        else:
            raise EmbedderError(f"Gemini embedding call failed: {last}") from last

        if len(vectors) != len(batch):
            if len(batch) == 1:
                raise EmbedderError("Gemini returned no embedding for the input")
            # Some endpoints accept one input per request; fall back to that.
            return [self._embed_batch([text], task_type)[0] for text in batch]
        return vectors

    def _embed(self, texts: Sequence[str], task_type: str) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            rows.extend(self._embed_batch(texts[i:i + self.batch_size], task_type))
        return np.asarray(rows, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_QUERY")


# -------------------------------------------------------------- test / offline

class HashingEmbedder:
    """Deterministic signed feature hashing of stemmed words plus character
    trigrams. Needs no model, network or API key. It captures word overlap, NOT
    meaning, so it is **not** a pretrained embedding model: use it for unit tests
    and offline development (EMBEDDING_BACKEND=hashing), never for the final demo."""

    def __init__(self, dim: int = 512):
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _add(self, vec: np.ndarray, feature: str, weight: float) -> None:
        h = zlib.crc32(feature.encode("utf-8"))
        vec[h % self.dim] += weight if (h >> 31) & 1 else -weight

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in analyze(text):
            self._add(vec, "w:" + token, 1.0)
            padded = f"^{token}$"
            if len(padded) >= 5:
                for i in range(len(padded) - 2):
                    self._add(vec, "g:" + padded[i:i + 3], 0.3)
        return vec

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        if not len(texts):
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(list(texts))

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(list(texts))


# -------------------------------------------------------------------- factory

def build_embedder(backend: str | None = None) -> Embedder:
    """Create the embedder named by `backend` or the EMBEDDING_BACKEND variable.

    "auto" (default): local sentence-transformers model if installed, otherwise
    Gemini if a key is configured, otherwise EmbedderUnavailable with setup
    instructions. It never silently falls back to the non-pretrained hashing
    embedder."""
    _load_env()
    choice = (backend or os.getenv("EMBEDDING_BACKEND") or "auto").strip().lower()
    if choice in ("hashing", "hash"):
        return HashingEmbedder()
    if choice in ("sentence-transformers", "sentence_transformers", "st", "local"):
        return SentenceTransformerEmbedder()
    if choice == "gemini":
        return GeminiEmbedder()
    if choice == "auto":
        if importlib.util.find_spec("sentence_transformers") is not None:
            return SentenceTransformerEmbedder()
        try:
            return GeminiEmbedder()
        except EmbedderUnavailable as gemini_problem:
            raise EmbedderUnavailable(
                "No embedding backend is available. Either `pip install "
                "sentence-transformers` (local, recommended) or set GEMINI_API_KEY "
                f"(Gemini embeddings). Gemini said: {gemini_problem}. For tests only, "
                "EMBEDDING_BACKEND=hashing works without either.") from gemini_problem
    raise EmbedderError(
        f"Unknown EMBEDDING_BACKEND {choice!r}; use auto, sentence-transformers, gemini or hashing.")
