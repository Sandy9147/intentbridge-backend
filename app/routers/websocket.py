"""
WebSocket Router
================
Provides real-time analysis over a persistent WebSocket connection.

Protocol:
  1. Client connects to /api/v1/ws/{conversation_id}?api_key=<key>
  2. Server sends WSConnectedEvent immediately.
  3. Client sends JSON: {"text": "...", "speaker": "A"}
  4. Server responds with WSAnalysisEvent (full AnalysisResult).
  5. On error: WSErrorEvent with code and detail.
  6. Connection stays open until client disconnects.

Rate limiting:
  Per-connection message rate limiter (WS_RATE_LIMIT_RPM).
  Exceeding it sends a WSErrorEvent(code=429) — does NOT close the connection.

Authentication:
  API key passed as ?api_key= query parameter (browser WS API limitation).
  If API_KEY is empty, auth is disabled.

Error handling:
  - Invalid JSON → WSErrorEvent(400)
  - Validation error → WSErrorEvent(422)
  - Rate limit → WSErrorEvent(429)
  - NLP error → WSErrorEvent(500)
  - Conversation not found → WSErrorEvent(404)
  - Auth failure → close with code 4001
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from pydantic import ValidationError

from app.middleware.auth import verify_auth_token, verify_ws_api_key
from app.middleware.rate_limit import WebSocketRateLimiter
from app.nlp.ambiguity import detect_ambiguity
from app.nlp.detector import analyse_message
from app.nlp.embedder import EmbedderSingleton
from app.nlp.similarity import calculate_similarity
from app.schemas.models import (
    WSAnalysisEvent,
    WSConnectedEvent,
    WSErrorEvent,
    WSMessageIn,
)
from app.services.rephraser import generate_rephrase_suggestions
from app.storage.conversation_store import get_store
from app.core.exceptions import ConversationNotFoundError, EmbeddingError

logger = logging.getLogger(__name__)
router = APIRouter()

# Shared threadpool for NLP work — reuse the same one as analysis router
_ws_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ws-nlp")


def _ws_pipeline(conversation_id: str, msg_in: WSMessageIn):
    """Synchronous NLP pipeline for WebSocket — runs in threadpool."""
    store    = get_store()
    embedder = EmbedderSingleton.get()

    embedding          = embedder.embed(msg_in.text)
    new_msg, history   = store.add_message(
        conversation_id=conversation_id,
        text=msg_in.text,
        speaker=msg_in.speaker,
        embedding=embedding,
    )
    similarity = calculate_similarity(embedding, history)
    ambiguity  = detect_ambiguity(msg_in.text)
    rephrase   = generate_rephrase_suggestions(msg_in.text, ambiguity)
    result     = analyse_message(
        conversation_id=conversation_id,
        message_id=new_msg.message_id,
        ambiguity=ambiguity,
        similarity=similarity,
        rephrase_suggestions=rephrase,
    )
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


async def _send_json(ws: WebSocket, payload: dict) -> None:
    """Helper: send a dict as JSON text frame, ignoring disconnected errors."""
    try:
        await ws.send_text(json.dumps(payload, default=str))
    except Exception:
        pass  # Connection already closed — caller handles disconnect


@router.websocket("/ws/{conversation_id}")
async def websocket_analyse(
    websocket: WebSocket,
    conversation_id: str,
    api_key: Optional[str] = Query(None, alias="api_key"),
    token: Optional[str] = Query(None, alias="token"),
):
    """
    Real-time analysis WebSocket.

    Connect to: ws://host/api/v1/ws/{conversation_id}?api_key=<key>

    The conversation must already exist (create it via POST /conversations first).
    """
    # ---- Accept first — WebSocket protocol requires accept() before close() ----
    # Calling close() before accept() violates RFC 6455 and causes starlette's
    # TestClient to raise a raw WebSocketDisconnect instead of a clean close frame.
    await websocket.accept()

    # ---- Auth check (post-accept) ----------------------------------------
    key_ok = verify_ws_api_key(api_key)
    token_ok = verify_auth_token(token)
    if not key_ok and not token_ok:
        await _send_json(websocket, WSErrorEvent(
            code=4001, detail="Invalid or missing authentication token."
        ).model_dump())
        await websocket.close(code=4001, reason="Invalid or missing authentication token.")
        logger.warning("WS auth failure: conv=%s", conversation_id)
        return

    # ---- Verify conversation exists (post-accept) ------------------------
    store = get_store()
    try:
        store.get_conversation(conversation_id)
    except ConversationNotFoundError:
        await _send_json(websocket, WSErrorEvent(
            code=4004, detail=f"Conversation '{conversation_id}' not found."
        ).model_dump())
        await websocket.close(code=4004, reason=f"Conversation '{conversation_id}' not found.")
        return
    logger.info("WS connected: conv=%s", conversation_id)

    # ---- Send connected event --------------------------------------------
    await _send_json(websocket, WSConnectedEvent(
        conversation_id=conversation_id
    ).model_dump())

    rate_limiter = WebSocketRateLimiter()
    loop = asyncio.get_running_loop()

    # ---- Message loop ----------------------------------------------------
    try:
        while True:
            try:
                raw = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("WS disconnected: conv=%s", conversation_id)
                break

            # Rate limit check
            if not rate_limiter.is_allowed():
                await _send_json(websocket, WSErrorEvent(
                    code=429,
                    detail=f"Rate limit exceeded. Max {rate_limiter._max} messages/minute.",
                ).model_dump())
                continue

            # Parse JSON
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await _send_json(websocket, WSErrorEvent(
                    code=400, detail="Invalid JSON payload."
                ).model_dump())
                continue

            # Validate message schema
            try:
                msg_in = WSMessageIn(**data)
            except ValidationError as e:
                await _send_json(websocket, WSErrorEvent(
                    code=422, detail=str(e)
                ).model_dump())
                continue

            # Run NLP pipeline in threadpool
            try:
                result = await loop.run_in_executor(
                    _ws_executor,
                    partial(_ws_pipeline, conversation_id, msg_in),
                )
            except ConversationNotFoundError as e:
                await _send_json(websocket, WSErrorEvent(
                    code=404, detail=str(e)
                ).model_dump())
                break
            except EmbeddingError as e:
                await _send_json(websocket, WSErrorEvent(
                    code=500, detail=f"NLP error: {e}"
                ).model_dump())
                continue
            except Exception as e:
                logger.exception("WS pipeline error: conv=%s", conversation_id)
                await _send_json(websocket, WSErrorEvent(
                    code=500, detail="Internal analysis error."
                ).model_dump())
                continue

            # Send analysis result
            await _send_json(websocket, WSAnalysisEvent(data=result).model_dump())

    except Exception:
        logger.exception("Unexpected WS error: conv=%s", conversation_id)
    finally:
        logger.info("WS session ended: conv=%s", conversation_id)
