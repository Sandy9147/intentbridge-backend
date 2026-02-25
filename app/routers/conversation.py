"""
Conversation Router
===================
Endpoints for managing conversation sessions (create, list, get, delete).
No NLP is performed here — this is pure session management.
"""

from fastapi import APIRouter, status
from datetime import datetime, timezone

from app.schemas.models import (
    ConversationCreateResponse,
    ConversationDetailResponse,
    ConversationListResponse,
)
from app.storage.conversation_store import get_store

router = APIRouter()


@router.post(
    "/conversations",
    response_model=ConversationCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation session",
)
async def create_conversation() -> ConversationCreateResponse:
    """
    Creates a new, empty conversation.

    Returns a `conversation_id` you must pass to all subsequent
    `/analyse` and `/conversations/{id}` calls.
    """
    store = get_store()
    conv = store.create_conversation()
    return ConversationCreateResponse(
        conversation_id=conv.conversation_id,
        created_at=conv.created_at,
    )


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List all active conversations",
)
async def list_conversations() -> ConversationListResponse:
    """Returns a summary of all in-memory conversations."""
    return get_store().list_conversations()


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get full conversation history",
)
async def get_conversation(conversation_id: str) -> ConversationDetailResponse:
    """
    Returns all messages stored in a conversation.

    Note: embeddings are **not** returned (they are internal implementation detail).
    """
    store = get_store()
    conv = store.get_conversation(conversation_id)  # raises 404 if missing
    return conv.to_detail()


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and all its messages",
)
async def delete_conversation(conversation_id: str) -> None:
    """Permanently removes the conversation from memory."""
    get_store().delete_conversation(conversation_id)
