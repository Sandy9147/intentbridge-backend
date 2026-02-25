"""
Export Router
=============
Endpoints to export conversation history with full analysis data.

Supported formats:
  - JSON  : GET /conversations/{id}/export?format=json
  - CSV   : GET /conversations/{id}/export?format=csv

The export reads from SQLite so it includes persisted risk scores
even for conversations that may have been partially reloaded.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response, StreamingResponse

from app.core.config import settings
from app.core.exceptions import ConversationNotFoundError
from app.db.database import db_export_conversation
from app.schemas.models import ConversationExport, ExportedMessage
from app.storage.conversation_store import get_store

logger = logging.getLogger(__name__)
router = APIRouter()


def _build_export(conversation_id: str) -> ConversationExport:
    """
    Build export payload.
    Prefers SQLite data (has risk scores); falls back to in-memory store
    if SQLite is disabled.
    """
    # Verify conversation exists in memory first
    store = get_store()
    conv = store.get_conversation(conversation_id)  # raises 404 if missing

    if not settings.DISABLE_SQLITE:
        db_data = db_export_conversation(conversation_id)
        if db_data:
            raw_msgs = db_data.get("messages", [])
            messages = [
                ExportedMessage(
                    message_id=m["id"],
                    sequence_num=m["sequence_num"],
                    text=m["text"],
                    speaker=m["speaker"],
                    timestamp=m["timestamp"],
                    risk_level=m.get("risk_level"),
                    risk_score=m.get("risk_score"),
                    ambiguity_score=m.get("ambiguity_score"),
                    similarity_score=m.get("similarity_score"),
                    warning=m.get("warning"),
                )
                for m in raw_msgs
            ]
            return ConversationExport(
                conversation_id=conversation_id,
                created_at=db_data.get("created_at", ""),
                last_updated=db_data.get("last_updated"),
                total_messages=len(messages),
                messages=messages,
            )

    # Fallback: build from in-memory store (no risk scores available from here)
    detail = conv.to_detail()
    messages = [
        ExportedMessage(
            message_id=m.message_id,
            sequence_num=i + 1,
            text=m.text,
            speaker=m.speaker.value,
            timestamp=m.timestamp.isoformat(),
            risk_level=m.risk_level.value if m.risk_level else None,
            risk_score=m.risk_score,
            ambiguity_score=None,
            similarity_score=None,
            warning=None,
        )
        for i, m in enumerate(detail.messages)
    ]
    return ConversationExport(
        conversation_id=conversation_id,
        created_at=conv.created_at.isoformat(),
        last_updated=conv.last_updated.isoformat() if conv.last_updated else None,
        total_messages=len(messages),
        messages=messages,
    )


@router.get(
    "/conversations/{conversation_id}/export",
    summary="Export conversation with full analysis data (JSON or CSV)",
    responses={
        200: {"description": "Exported conversation data"},
        404: {"description": "Conversation not found"},
    },
)
async def export_conversation(
    conversation_id: str,
    format: Literal["json", "csv"] = Query("json", description="Export format: json or csv"),
) -> Response:
    """
    Export a full conversation including per-message risk scores, warnings,
    and ambiguity/similarity breakdowns.

    - `format=json` → application/json download
    - `format=csv`  → text/csv download (one row per message)
    """
    export_data = _build_export(conversation_id)
    timestamp   = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_name   = f"conversation_{conversation_id[:8]}_{timestamp}"

    if format == "json":
        content = json.dumps(export_data.model_dump(), default=str, indent=2)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{base_name}.json"'},
        )

    # CSV export
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "sequence_num", "message_id", "speaker", "text", "timestamp",
        "risk_level", "risk_score", "ambiguity_score", "similarity_score", "warning",
    ])
    for msg in export_data.messages:
        writer.writerow([
            msg.sequence_num,
            msg.message_id,
            msg.speaker,
            msg.text,
            msg.timestamp,
            msg.risk_level or "",
            msg.risk_score if msg.risk_score is not None else "",
            msg.ambiguity_score if msg.ambiguity_score is not None else "",
            msg.similarity_score if msg.similarity_score is not None else "",
            msg.warning or "",
        ])
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{base_name}.csv"'},
    )
