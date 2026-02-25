"""
SQLite Persistence Layer
========================
BUG FIX: executescript() commits implicitly and resets PRAGMA foreign_keys=OFF.
We now use individual conn.execute() calls inside explicit BEGIN/COMMIT.
This preserves foreign_keys=ON for cascade deletes to work correctly.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, List, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

_local = threading.local()


def _get_connection() -> sqlite3.Connection:
    """Return thread-local SQLite connection, creating it if needed."""
    if not hasattr(_local, "conn") or _local.conn is None:
        db_path = settings.SQLITE_URL.replace("sqlite:///", "")
        conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")   # must be per-connection
        conn.row_factory = sqlite3.Row
        _local.conn = conn
    return _local.conn


@contextmanager
def _tx() -> Iterator[sqlite3.Connection]:
    conn = _get_connection()
    conn.execute("BEGIN")
    try:
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def init_db() -> None:
    """
    Create tables if they don't exist.
    BUG FIX: Uses individual execute() calls instead of executescript()
    so PRAGMA foreign_keys=ON stays in effect on this connection.
    """
    if settings.DISABLE_SQLITE:
        logger.info("SQLite disabled — skipping DB init.")
        return
    conn = _get_connection()
    conn.execute("BEGIN")
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id           TEXT PRIMARY KEY,
                created_at   TEXT NOT NULL,
                last_updated TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id               TEXT PRIMARY KEY,
                conversation_id  TEXT NOT NULL
                                 REFERENCES conversations(id) ON DELETE CASCADE,
                text             TEXT NOT NULL,
                speaker          TEXT NOT NULL,
                timestamp        TEXT NOT NULL,
                sequence_num     INTEGER NOT NULL,
                risk_level       TEXT,
                risk_score       REAL,
                ambiguity_score  REAL,
                similarity_score REAL,
                warning          TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conv
            ON messages(conversation_id, sequence_num)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            TEXT PRIMARY KEY,
                full_name     TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_users_email
            ON users(email)
        """)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    logger.info("SQLite DB initialised: %s", settings.SQLITE_URL)


# ---------------------------------------------------------------------------
# Conversation operations
# ---------------------------------------------------------------------------

def db_create_conversation(conversation_id: str, created_at: datetime) -> None:
    if settings.DISABLE_SQLITE:
        return
    with _tx() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO conversations(id, created_at) VALUES (?, ?)",
            (conversation_id, created_at.isoformat()),
        )


def db_delete_conversation(conversation_id: str) -> None:
    if settings.DISABLE_SQLITE:
        return
    with _tx() as conn:
        conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))


def db_list_conversations() -> List[dict]:
    if settings.DISABLE_SQLITE:
        return []
    conn = _get_connection()
    rows = conn.execute(
        "SELECT id, created_at, last_updated FROM conversations ORDER BY created_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Message operations
# ---------------------------------------------------------------------------

def db_insert_message(
    message_id: str,
    conversation_id: str,
    text: str,
    speaker: str,
    timestamp: datetime,
    sequence_num: int,
    risk_level: Optional[str] = None,
    risk_score: Optional[float] = None,
    ambiguity_score: Optional[float] = None,
    similarity_score: Optional[float] = None,
    warning: Optional[str] = None,
) -> None:
    if settings.DISABLE_SQLITE:
        return
    with _tx() as conn:
        conn.execute(
            """INSERT INTO messages
               (id, conversation_id, text, speaker, timestamp, sequence_num,
                risk_level, risk_score, ambiguity_score, similarity_score, warning)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (message_id, conversation_id, text, speaker, timestamp.isoformat(),
             sequence_num, risk_level, risk_score, ambiguity_score, similarity_score, warning),
        )
        conn.execute(
            "UPDATE conversations SET last_updated=? WHERE id=?",
            (timestamp.isoformat(), conversation_id),
        )


def db_get_messages(conversation_id: str) -> List[dict]:
    if settings.DISABLE_SQLITE:
        return []
    conn = _get_connection()
    rows = conn.execute(
        """SELECT id, conversation_id, text, speaker, timestamp,
                  sequence_num, risk_level, risk_score,
                  ambiguity_score, similarity_score, warning
           FROM messages WHERE conversation_id=?
           ORDER BY sequence_num ASC""",
        (conversation_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def db_export_conversation(conversation_id: str) -> dict:
    if settings.DISABLE_SQLITE:
        return {}
    conn = _get_connection()
    conv_row = conn.execute(
        "SELECT * FROM conversations WHERE id=?", (conversation_id,)
    ).fetchone()
    if not conv_row:
        return {}
    msgs = db_get_messages(conversation_id)
    return {
        "conversation_id": conv_row["id"],
        "created_at": conv_row["created_at"],
        "last_updated": conv_row["last_updated"],
        "messages": msgs,
    }


def db_create_user(
    *,
    user_id: str,
    full_name: str,
    email: str,
    password_hash: str,
    created_at: datetime,
) -> None:
    if settings.DISABLE_SQLITE:
        raise RuntimeError("SQLite disabled.")
    with _tx() as conn:
        conn.execute(
            """INSERT INTO users (id, full_name, email, password_hash, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (user_id, full_name, email.lower(), password_hash, created_at.isoformat()),
        )


def db_get_user_by_email(email: str) -> Optional[dict]:
    if settings.DISABLE_SQLITE:
        return None
    conn = _get_connection()
    row = conn.execute(
        "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email=?",
        (email.lower(),),
    ).fetchone()
    return dict(row) if row else None
