"""
Analysis Router
===============
Core NLP pipeline: embed → similarity → ambiguity → rephrase → risk verdict.

Pipeline per message:
  1. Validate input (Pydantic)
  2. Embed message text (EmbedderSingleton, threadpool)
  3. Atomic snapshot-then-append to ConversationStore
  4. Calculate semantic similarity vs. context
  5. Detect ambiguous language
  6. Generate concrete rephrase suggestions
  7. Combine into risk verdict
  8. Persist risk data to SQLite
  9. Return AnalysisResult

Route ordering: batch-analyse BEFORE /{conversation_id}/analyse
to prevent FastAPI matching "batch-analyse" as a path parameter.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from fastapi import APIRouter, status

from app.nlp.ambiguity import detect_ambiguity
from app.nlp.detector import analyse_message
from app.nlp.embedder import EmbedderSingleton
from app.nlp.similarity import calculate_similarity
from app.schemas.models import (
    AnalysisResult,
    BatchAnalysisRequest,
    BatchAnalysisResponse,
    MessageIn,
    RiskLevel,
)
from app.services.rephraser import generate_rephrase_suggestions
from app.storage.conversation_store import get_store

logger = logging.getLogger(__name__)
router = APIRouter()

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nlp-worker")


def shutdown_executor() -> None:
    """Drain executor. Called from app lifespan on shutdown."""
    _executor.shutdown(wait=True)
    logger.info("NLP executor shut down.")


# ---------------------------------------------------------------------------
# Full NLP pipeline (synchronous — runs in threadpool)
# ---------------------------------------------------------------------------

def _run_pipeline(conversation_id: str, message: MessageIn) -> AnalysisResult:
    store    = get_store()
    embedder = EmbedderSingleton.get()

    # 1. Embed
    embedding = embedder.embed(message.text)

    # 2. Atomic snapshot + append
    new_msg, history = store.add_message(
        conversation_id=conversation_id,
        text=message.text,
        speaker=message.speaker,
        embedding=embedding,
    )

    # 3. Similarity
    similarity = calculate_similarity(embedding, history)

    # 4. Ambiguity
    ambiguity = detect_ambiguity(message.text)

    # 5. Rephrase suggestions
    rephrase = generate_rephrase_suggestions(message.text, ambiguity)

    # 6. Verdict
    result = analyse_message(
        conversation_id=conversation_id,
        message_id=new_msg.message_id,
        ambiguity=ambiguity,
        similarity=similarity,
        rephrase_suggestions=rephrase,
    )

    # 7. Persist risk data back to SQLite
    store.persist_risk_to_db(
        conversation_id=conversation_id,
        message_id=new_msg.message_id,
        risk_level=result.risk_level.value,
        risk_score=result.risk_score,
        ambiguity_score=ambiguity.ambiguity_score,
        similarity_score=similarity.similarity_score,
        warning=result.warning,
    )

    return result


# ---------------------------------------------------------------------------
# Endpoints — batch FIRST to avoid path param collision
# ---------------------------------------------------------------------------

@router.post(
    "/conversations/batch-analyse",
    response_model=BatchAnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyse multiple messages in sequence",
)
async def analyse_batch(payload: BatchAnalysisRequest) -> BatchAnalysisResponse:
    """
    Submit multiple messages for sequential analysis.
    Creates a new conversation if conversation_id is not provided.
    Each message sees all previous ones as context.
    """
    store = get_store()
    conv = (store.get_conversation(payload.conversation_id)
            if payload.conversation_id
            else store.create_conversation())

    results: list[AnalysisResult] = []
    loop = asyncio.get_running_loop()

    for message in payload.messages:
        result = await loop.run_in_executor(
            _executor, partial(_run_pipeline, conv.conversation_id, message)
        )
        results.append(result)

    return BatchAnalysisResponse(
        conversation_id=conv.conversation_id,
        results=results,
        total_analysed=len(results),
        high_risk_count=sum(1 for r in results if r.risk_level == RiskLevel.HIGH),
        medium_risk_count=sum(1 for r in results if r.risk_level == RiskLevel.MEDIUM),
    )


@router.post(
    "/conversations/{conversation_id}/analyse",
    response_model=AnalysisResult,
    status_code=status.HTTP_200_OK,
    summary="Analyse a single message for context collapse / ambiguity",
)
async def analyse_single(conversation_id: str, message: MessageIn) -> AnalysisResult:
    """
    Submit one message to an existing conversation for real-time analysis.
    Returns risk level, score, warning, suggestions, and concrete rewrites.
    Message is stored and becomes context for future messages.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _executor, partial(_run_pipeline, conversation_id, message)
    )
