"""
NLP Embedder
============
Wraps SentenceTransformer as a thread-safe singleton.

Why singleton?
  The model weights are ~90 MB. Loading them on every request would be
  catastrophically slow. One load at startup, shared across all requests.

Thread safety:
  FastAPI runs in an async event loop but may call sync code in a thread pool.
  We use a threading.Lock for the rare simultaneous-initialisation race.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional
import os
import hashlib

import numpy as np

from app.core.config import settings
from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class EmbedderSingleton:
    """Lazy-loading, thread-safe singleton for the SentenceTransformer model."""

    _instance: Optional["EmbedderSingleton"] = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        # Development helper: allow running the backend without the
        # heavy `sentence-transformers` dependency by setting
        # the environment variable `DEV_NO_MODEL=1`.
        # In that case we create a tiny deterministic fallback that
        # produces normalized vectors based on a SHA256 hash of the text.
        # Prefer pydantic settings value (reads .env). Fall back to env var.
        dev_no_model = getattr(settings, "DEV_NO_MODEL", False)
        if not dev_no_model:
            dev_no_model = os.getenv("DEV_NO_MODEL", "0") in ("1", "true", "True")
        if dev_no_model:
            logger.warning("DEV_NO_MODEL is set — using deterministic dummy embedder.")
            class _DummyModel:
                def __init__(self, dim: int = 128):
                    self.dim = dim

                def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
                    single = isinstance(texts, str)
                    items = [texts] if single else list(texts)
                    out = []
                    for t in items:
                        h = hashlib.sha256(t.encode("utf-8") if isinstance(t, str) else str(t).encode("utf-8")).digest()
                        # Expand/replicate bytes to floats in range [0,1]
                        vals = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
                        # Repeat or trim to desired dim
                        desired = self.dim
                        if vals.size < desired:
                            vals = np.tile(vals, int(np.ceil(desired / vals.size)))[:desired]
                        else:
                            vals = vals[:desired]
                        vec = vals / 255.0
                        # Center to [-0.5,0.5] then normalize
                        vec = vec - 0.5
                        norm = np.linalg.norm(vec)
                        if norm != 0:
                            vec = vec / norm
                        out.append(vec)
                    result = out[0] if single else np.vstack(out)
                    return result

            self._model = _DummyModel(dim=128)
            logger.info("Dummy embedder ready (dim=%d).", 128)
            return

        # Import deferred so the module loads even if sentence-transformers
        # is not yet installed (helps with tests that mock it).
        from sentence_transformers import SentenceTransformer  # type: ignore

        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------

    @classmethod
    def get(cls) -> "EmbedderSingleton":
        """Return the singleton, creating it if necessary (thread-safe)."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:          # double-checked locking
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Release the model (useful for testing or graceful shutdown)."""
        with cls._lock:
            cls._instance = None

    @classmethod
    def is_loaded(cls) -> bool:
        """BUG 9 FIX: public check avoids accessing private _instance externally."""
        return cls._instance is not None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """
        Convert a text string into a unit-norm embedding vector.

        Returns:
            np.ndarray of shape (D,) where D = model dimension (384 for MiniLM).

        Raises:
            EmbeddingError: if the model returns an unexpected result.
        """
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Cannot embed empty or non-string text.")

        try:
            # SentenceTransformer.encode returns np.ndarray by default.
            # normalize_embeddings=True makes cosine similarity == dot product,
            # which is faster and numerically more stable.
            vector: np.ndarray = self._model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.exception("Embedding failed for text: %.80s", text)
            raise EmbeddingError(f"Model encoding failed: {exc}") from exc

        if not isinstance(vector, np.ndarray) or vector.ndim != 1:
            raise EmbeddingError(
                f"Unexpected embedding shape: {getattr(vector, 'shape', type(vector))}"
            )

        return vector

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed multiple texts at once (faster than calling embed() in a loop).

        Returns:
            np.ndarray of shape (N, D).
        """
        if not texts:
            raise EmbeddingError("texts list must not be empty.")

        stripped = [t.strip() for t in texts]
        if any(not t for t in stripped):
            raise EmbeddingError("All texts in batch must be non-empty.")

        try:
            vectors: np.ndarray = self._model.encode(
                stripped,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.exception("Batch embedding failed.")
            raise EmbeddingError(f"Batch model encoding failed: {exc}") from exc

        return vectors
