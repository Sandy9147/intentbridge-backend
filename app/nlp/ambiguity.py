"""
Ambiguity Detector
==================
Scans message text for linguistic markers of vagueness, uncertainty,
or missing specificity.

Two detection layers:
  1. Vague word / phrase list  — general fuzziness ("soon", "maybe", "it")
  2. Temporal vagueness subset — specifically time ambiguity ("asap", "later")

Score is calculated as the fraction of unique ambiguous markers found,
normalised by a ceiling constant to keep the scale bounded and meaningful.

All matching is:
  - Case-insensitive
  - Whole-word / whole-phrase (won't fire "mostly" for "most")
  - Phrase-aware (multi-word entries checked before single-word ones to
    prevent "a bit" matching as two separate single-word hits)
"""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

from app.core.config import settings
from app.schemas.models import AmbiguityDetail

logger = logging.getLogger(__name__)

# Pre-compile per-phrase patterns at import time (fast at request time).
# Sort by length descending so multi-word phrases match before sub-words.
_VAGUE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (phrase, re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE))
    for phrase in sorted(settings.VAGUE_WORDS, key=len, reverse=True)
]

_TEMPORAL_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (phrase, re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE))
    for phrase in sorted(settings.TEMPORAL_VAGUE, key=len, reverse=True)
]

# BUG-A GUARD: TEMPORAL_VAGUE must be a subset of VAGUE_WORDS.
# If not, temporal hits appear in found_temporal_vague but not found_vague_words,
# breaking the suggestion logic in detector.py that subtracts one from the other.
_temporal_not_in_vague = [t for t in settings.TEMPORAL_VAGUE if t not in settings.VAGUE_WORDS]
if _temporal_not_in_vague:
    raise RuntimeError(
        f"Configuration error: TEMPORAL_VAGUE contains words not in VAGUE_WORDS: "
        f"{_temporal_not_in_vague}. Add them to VAGUE_WORDS in config.py."
    )

# Normalisation ceiling: a message with this many unique ambiguous hits gets score 1.0.
_SCORE_CEILING = 5


def _find_matches(text: str, patterns: List[Tuple[str, re.Pattern]]) -> List[str]:
    """
    Return a deduplicated list of matched phrases, preserving first-found order.

    Strategy: scan patterns in longest-first order.  Once a span of text has
    been matched, mark those character positions as consumed so shorter
    sub-patterns don't double-count overlapping text.
    """
    consumed: set[int] = set()
    found: list[str] = []

    for phrase, pattern in patterns:
        for match in pattern.finditer(text):
            span_chars = set(range(match.start(), match.end()))
            if span_chars & consumed:
                continue             # overlaps already-matched region — skip
            consumed |= span_chars
            if phrase not in found:  # deduplicate
                found.append(phrase)

    return found


def detect_ambiguity(text: str) -> AmbiguityDetail:
    """
    Analyse a message for ambiguous language.

    Args:
        text: The raw message text (already stripped of leading/trailing space).

    Returns:
        AmbiguityDetail with:
          - found_vague_words:    all general vague markers detected
          - found_temporal_vague: subset that are time-specific
          - ambiguity_score:      float in [0, 1]
    """
    if not text or not text.strip():
        return AmbiguityDetail(
            found_vague_words=[],
            found_temporal_vague=[],
            ambiguity_score=0.0,
        )

    vague_found    = _find_matches(text, _VAGUE_PATTERNS)
    temporal_found = _find_matches(text, _TEMPORAL_PATTERNS)

    # Unique hit count — temporal hits are a subset of vague hits so we
    # count the union (just use len(vague_found) since temporals are already
    # included if they appear in the vague list).
    hit_count = len(vague_found)

    # Extra weight for temporal ambiguity (the most communication-dangerous kind).
    temporal_bonus = len(temporal_found) * 0.5
    raw_score = (hit_count + temporal_bonus) / _SCORE_CEILING
    score = round(min(1.0, max(0.0, raw_score)), 4)

    logger.debug(
        "Ambiguity: vague=%s temporal=%s score=%.4f",
        vague_found, temporal_found, score,
    )

    return AmbiguityDetail(
        found_vague_words=vague_found,
        found_temporal_vague=temporal_found,
        ambiguity_score=score,
    )
