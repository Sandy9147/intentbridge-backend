"""
Conversation Store
==================
Thread-safe in-memory store for conversations and embeddings.
All writes are also persisted to SQLite (unless DISABLE_SQLITE=True).

Embeddings are binary numpy arrays — they live only in memory.
SQLite stores message text + metadata for durability.
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.core.exceptions import (
    ConversationLimitError,
    ConversationNotFoundError,
    MessageLimitError,
)
from app.db.database import (
    db_create_conversation,
    db_delete_conversation,
    db_insert_message,
)
from app.schemas.models import (
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummary,
    RiskLevel,
    Speaker,
    StoredMessage,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal data containers
# ---------------------------------------------------------------------------

class _Message:
    __slots__ = ("message_id", "text", "speaker", "timestamp", "embedding",
                 "risk_level", "risk_score")

    def __init__(self, text: str, speaker: Speaker, embedding: np.ndarray,
                 risk_level: Optional[RiskLevel] = None,
                 risk_score: Optional[float] = None) -> None:
        self.message_id: str        = str(uuid.uuid4())
        self.text:       str        = text
        self.speaker:    Speaker    = speaker
        self.timestamp:  datetime   = datetime.now(timezone.utc)
        self.embedding:  np.ndarray = embedding
        self.risk_level: Optional[RiskLevel] = risk_level
        self.risk_score: Optional[float]     = risk_score

    def to_schema(self) -> StoredMessage:
        return StoredMessage(
            message_id=self.message_id,
            text=self.text,
            speaker=self.speaker,
            timestamp=self.timestamp,
            risk_level=self.risk_level,
            risk_score=self.risk_score,
        )


class _Conversation:
    __slots__ = ("conversation_id", "created_at", "last_updated", "_messages", "_lock")

    def __init__(self) -> None:
        self.conversation_id: str              = str(uuid.uuid4())
        self.created_at:      datetime         = datetime.now(timezone.utc)
        self.last_updated:    Optional[datetime] = None
        self._messages:       List[_Message]   = []
        self._lock:           threading.Lock   = threading.Lock()

    def snapshot_history_and_add(
        self,
        text: str,
        speaker: Speaker,
        embedding: np.ndarray,
    ) -> Tuple[List[np.ndarray], _Message]:
        """
        Atomically snapshot history embeddings THEN append new message.
        Returns (history_before, new_message).
        """
        with self._lock:
            if len(self._messages) >= settings.MAX_CONVERSATION_MESSAGES:
                raise MessageLimitError(
                    f"Conversation '{self.conversation_id}' reached max "
                    f"{settings.MAX_CONVERSATION_MESSAGES} messages."
                )
            history = [m.embedding for m in self._messages]
            msg = _Message(text=text, speaker=speaker, embedding=embedding)
            self._messages.append(msg)
            self.last_updated = msg.timestamp
            return history, msg

    def update_message_risk(
        self, message_id: str, risk_level: RiskLevel, risk_score: float
    ) -> None:
        """Backfill risk data on a message after analysis completes."""
        with self._lock:
            for m in self._messages:
                if m.message_id == message_id:
                    m.risk_level = risk_level
                    m.risk_score = risk_score
                    return

    def get_messages(self) -> List[_Message]:
        with self._lock:
            return list(self._messages)

    @property
    def message_count(self) -> int:
        with self._lock:
            return len(self._messages)

    def to_summary(self) -> ConversationSummary:
        return ConversationSummary(
            conversation_id=self.conversation_id,
            message_count=self.message_count,
            created_at=self.created_at,
            last_updated=self.last_updated,
        )

    def to_detail(self) -> ConversationDetailResponse:
        msgs = self.get_messages()
        return ConversationDetailResponse(
            conversation_id=self.conversation_id,
            message_count=len(msgs),
            created_at=self.created_at,
            last_updated=self.last_updated,
            messages=[m.to_schema() for m in msgs],
        )


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class ConversationStore:
    def __init__(self) -> None:
        self._conversations: Dict[str, _Conversation] = {}
        self._store_lock: threading.Lock = threading.Lock()

    # ---- Conversation CRUD -------------------------------------------------

    def create_conversation(self) -> _Conversation:
        with self._store_lock:
            if len(self._conversations) >= settings.MAX_CONVERSATIONS:
                raise ConversationLimitError()
            conv = _Conversation()
            self._conversations[conv.conversation_id] = conv

        # Persist to SQLite (outside store lock to avoid deadlock)
        try:
            db_create_conversation(conv.conversation_id, conv.created_at)
        except Exception as e:
            logger.warning("SQLite create_conversation failed: %s", e)

        logger.info("Created conversation: %s", conv.conversation_id)
        return conv

    def get_conversation(self, conversation_id: str) -> _Conversation:
        with self._store_lock:
            conv = self._conversations.get(conversation_id)
        if conv is None:
            raise ConversationNotFoundError(conversation_id)
        return conv

    def delete_conversation(self, conversation_id: str) -> None:
        with self._store_lock:
            if conversation_id not in self._conversations:
                raise ConversationNotFoundError(conversation_id)
            del self._conversations[conversation_id]

        try:
            db_delete_conversation(conversation_id)
        except Exception as e:
            logger.warning("SQLite delete_conversation failed: %s", e)

        logger.info("Deleted conversation: %s", conversation_id)

    def list_conversations(self) -> ConversationListResponse:
        with self._store_lock:
            convs = list(self._conversations.values())
        summaries = [c.to_summary() for c in convs]
        return ConversationListResponse(conversations=summaries, total=len(summaries))

    # ---- Message operations ------------------------------------------------

    def add_message(
        self,
        conversation_id: str,
        text: str,
        speaker: Speaker,
        embedding: np.ndarray,
    ) -> Tuple[_Message, List[np.ndarray]]:
        """
        Atomically snapshot history and append new message.
        Returns (new_message, history_before).
        """
        conv = self.get_conversation(conversation_id)
        history, new_msg = conv.snapshot_history_and_add(text, speaker, embedding)

        # Persist to SQLite (sequence_num = position after append)
        seq = conv.message_count  # length after append
        try:
            db_insert_message(
                message_id=new_msg.message_id,
                conversation_id=conversation_id,
                text=text,
                speaker=speaker.value,
                timestamp=new_msg.timestamp,
                sequence_num=seq,
            )
        except Exception as e:
            logger.warning("SQLite insert_message failed: %s", e)

        return new_msg, history

    def persist_risk_to_db(
        self,
        conversation_id: str,
        message_id: str,
        risk_level: str,
        risk_score: float,
        ambiguity_score: float,
        similarity_score: float,
        warning: Optional[str],
    ) -> None:
        """Update SQLite with risk analysis results after pipeline completes."""
        if settings.DISABLE_SQLITE:
            return
        try:
            from app.db.database import _get_connection, _tx
            with _tx() as conn:
                conn.execute(
                    """UPDATE messages SET risk_level=?, risk_score=?,
                       ambiguity_score=?, similarity_score=?, warning=?
                       WHERE id=?""",
                    (risk_level, risk_score, ambiguity_score,
                     similarity_score, warning, message_id),
                )
        except Exception as e:
            logger.warning("SQLite persist_risk failed: %s", e)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_store: Optional[ConversationStore] = None
_store_init_lock = threading.Lock()


def get_store() -> ConversationStore:
    global _store
    if _store is None:
        with _store_init_lock:
            if _store is None:
                _store = ConversationStore()
    return _store
