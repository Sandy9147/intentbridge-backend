"""
Similarity Calculator
=====================
Computes cosine similarity between a new message embedding and
the rolling context vector built from recent conversation history.

Design decisions:
  - Context vector = mean of the last N embeddings (configurable via settings).
  - Both inputs are already unit-normalised (from EmbedderSingleton),
    so cosine similarity = dot product — O(D) and numerically clean.
  - Returns a SimilarityDetail schema object, not raw floats, so the
    caller always gets a rich, well-typed result.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from app.core.config import settings
from app.schemas.models import SimilarityDetail

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two unit-norm vectors.

    Because both vectors come from EmbedderSingleton (normalize_embeddings=True),
    this is simply the dot product, which is safe and fast.
    Clipped to [0, 1] to handle tiny floating-point overshoots.
    """
    if a.shape != b.shape:
        raise ValueError(
            f"Vector shape mismatch: {a.shape} vs {b.shape}. "
            "Both must be same-dimension embeddings."
        )
    raw = float(np.dot(a, b))
    return max(0.0, min(1.0, raw))


def compute_context_vector(embeddings: List[np.ndarray]) -> np.ndarray:
    """
    Build a single context vector by averaging the provided embeddings.

    The result is re-normalised so cosine similarity arithmetic stays valid.

    Args:
        embeddings: List of unit-norm 1-D arrays, all same dimension.

    Returns:
        Unit-norm 1-D ndarray representing aggregate context meaning.

    Raises:
        ValueError: if embeddings list is empty or shapes are inconsistent.
    """
    if not embeddings:
        raise ValueError("Cannot compute context vector from empty list.")

    shapes = {e.shape for e in embeddings}
    if len(shapes) > 1:
        raise ValueError(f"Inconsistent embedding shapes in context: {shapes}")

    stacked = np.vstack(embeddings)          # (N, D)
    mean_vec = stacked.mean(axis=0)          # (D,)

    norm = np.linalg.norm(mean_vec)
    if norm < 1e-10:
        # Extremely rare edge case (all vectors perfectly cancel).
        # Return zero vector — similarity will be 0 (max risk signal).
        logger.warning("Context mean vector has near-zero norm; defaulting to zeros.")
        return mean_vec

    return mean_vec / norm                   # unit-normalise


def calculate_similarity(
    new_embedding: np.ndarray,
    history_embeddings: List[np.ndarray],
) -> SimilarityDetail:
    """
    Compare a new message embedding against conversation history.

    Args:
        new_embedding:      Unit-norm embedding of the incoming message.
        history_embeddings: Ordered list of unit-norm embeddings for
                            previous messages (oldest first).

    Returns:
        SimilarityDetail with score, context window info, and sufficiency flag.
    """
    sufficient = len(history_embeddings) >= settings.MIN_HISTORY_FOR_COMPARISON

    if not sufficient:
        # Not enough history — can't make a reliable comparison.
        return SimilarityDetail(
            similarity_score=1.0,          # default: assume aligned (no penalty)
            context_messages_used=0,
            sufficient_context=False,
        )

    # Take the most recent N messages as context window.
    window = history_embeddings[-settings.CONTEXT_WINDOW_SIZE:]
    context_vector = compute_context_vector(window)
    score = cosine_similarity(new_embedding, context_vector)

    logger.debug(
        "Similarity computed: %.4f (context window: %d msgs)", score, len(window)
    )

    return SimilarityDetail(
        similarity_score=round(score, 4),
        context_messages_used=len(window),
        sufficient_context=True,
    )
