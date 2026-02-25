"""
Detection Engine
================
Combines similarity + ambiguity signals into a risk verdict.

Risk formula:
  risk_score = 0.55 × (1 - similarity_score) + 0.45 × ambiguity_score

Risk levels:
  LOW    : score < 0.35
  MEDIUM : 0.35 ≤ score < 0.60
  HIGH   : score ≥ 0.60
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional

from app.core.config import settings
from app.schemas.models import (
    AmbiguityDetail,
    AnalysisResult,
    RephraseSuggestion,
    RiskLevel,
    SimilarityDetail,
)

logger = logging.getLogger(__name__)

_W_SIM = 0.55
_W_AMB = 0.45
_HIGH_THRESHOLD   = 0.60
_MEDIUM_THRESHOLD = 0.35


def _compute_risk_score(similarity: SimilarityDetail, ambiguity: AmbiguityDetail) -> float:
    sim_risk = (1.0 - similarity.similarity_score) if similarity.sufficient_context else 0.0
    risk = _W_SIM * sim_risk + _W_AMB * ambiguity.ambiguity_score
    return round(min(1.0, max(0.0, risk)), 4)


def _assign_risk_level(risk_score: float) -> RiskLevel:
    if risk_score >= _HIGH_THRESHOLD:
        return RiskLevel.HIGH
    if risk_score >= _MEDIUM_THRESHOLD:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _build_warning(
    risk_level: RiskLevel,
    ambiguity: AmbiguityDetail,
    similarity: SimilarityDetail,
) -> Optional[str]:
    if risk_level == RiskLevel.LOW:
        return None

    parts: list[str] = []

    if similarity.sufficient_context and similarity.similarity_score < settings.SIMILARITY_LOW_THRESHOLD:
        parts.append(
            f"This message seems semantically disconnected from the conversation "
            f"(similarity: {similarity.similarity_score:.0%})."
        )

    if ambiguity.found_temporal_vague:
        quoted = ", ".join(f'"{w}"' for w in ambiguity.found_temporal_vague)
        parts.append(f"Time-ambiguous language detected: {quoted}.")

    other_vague = [w for w in ambiguity.found_vague_words if w not in ambiguity.found_temporal_vague]
    if other_vague:
        quoted = ", ".join(f'"{w}"' for w in other_vague[:5])
        parts.append(f"Vague language detected: {quoted}.")

    if not parts:
        parts.append("Potential misunderstanding risk detected in this message.")

    prefix = "⚠️ Possible misunderstanding" if risk_level == RiskLevel.MEDIUM else "🚨 High misunderstanding risk"
    return f"{prefix}: {' '.join(parts)}"


def _build_suggestions(
    risk_level: RiskLevel,
    ambiguity: AmbiguityDetail,
    similarity: SimilarityDetail,
) -> List[str]:
    if risk_level == RiskLevel.LOW:
        return []

    suggestions: list[str] = []

    if ambiguity.found_temporal_vague:
        suggestions.append(
            "Replace vague time references ("
            + ", ".join(f'"{w}"' for w in ambiguity.found_temporal_vague)
            + ") with a specific date or time (e.g. 'by 5 PM today', 'by Friday 3 PM')."
        )

    vague_non_temporal = [w for w in ambiguity.found_vague_words if w not in ambiguity.found_temporal_vague]
    if vague_non_temporal:
        suggestions.append(
            "Clarify vague terms ("
            + ", ".join(f'"{w}"' for w in vague_non_temporal[:3])
            + ") with more specific language."
        )

    if similarity.sufficient_context and similarity.similarity_score < settings.SIMILARITY_LOW_THRESHOLD:
        suggestions.append(
            "Your message appears to shift topic abruptly. "
            "Consider adding a transition or explicitly linking it to the previous discussion."
        )

    if (similarity.sufficient_context
            and settings.SIMILARITY_LOW_THRESHOLD <= similarity.similarity_score < settings.SIMILARITY_HIGH_THRESHOLD):
        suggestions.append("Consider confirming that both parties are referring to the same subject.")

    return suggestions


def analyse_message(
    conversation_id: str,
    message_id: str,
    ambiguity: AmbiguityDetail,
    similarity: SimilarityDetail,
    rephrase_suggestions: Optional[List[RephraseSuggestion]] = None,
) -> AnalysisResult:
    """Combine signals into a final AnalysisResult."""
    risk_score  = _compute_risk_score(similarity, ambiguity)
    risk_level  = _assign_risk_level(risk_score)
    warning     = _build_warning(risk_level, ambiguity, similarity)
    suggestions = _build_suggestions(risk_level, ambiguity, similarity)

    logger.info("Analysis | conv=%s msg=%s level=%s score=%.4f",
                conversation_id, message_id, risk_level, risk_score)

    return AnalysisResult(
        conversation_id=conversation_id,
        message_id=message_id,
        risk_level=risk_level,
        risk_score=risk_score,
        warning=warning,
        suggestions=suggestions,
        rephrase_suggestions=rephrase_suggestions or [],
        ambiguity=ambiguity,
        similarity=similarity,
        timestamp=datetime.now(timezone.utc),
    )
