"""
Custom exceptions and FastAPI exception handlers.
All domain exceptions live here — routers stay clean.
"""

from fastapi import Request
from fastapi.responses import JSONResponse
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain exceptions
# ---------------------------------------------------------------------------

class ConversationNotFoundError(Exception):
    def __init__(self, conversation_id: str):
        self.conversation_id = conversation_id
        super().__init__(f"Conversation '{conversation_id}' not found.")


class ConversationLimitError(Exception):
    """In-memory conversation store is full."""


class MessageLimitError(Exception):
    """Single conversation reached message cap."""


class EmbeddingError(Exception):
    """NLP model failed to produce an embedding."""


class AuthenticationError(Exception):
    """Invalid or missing API key."""


class RateLimitError(Exception):
    """Client exceeded rate limit."""


class WebSocketError(Exception):
    """WebSocket-level protocol error."""


# ---------------------------------------------------------------------------
# HTTP Handlers
# ---------------------------------------------------------------------------

async def conversation_not_found_handler(request: Request, exc: ConversationNotFoundError) -> JSONResponse:
    logger.warning("ConversationNotFound: %s", exc)
    return JSONResponse(status_code=404, content={"detail": str(exc), "conversation_id": exc.conversation_id})


async def conversation_limit_handler(request: Request, exc: ConversationLimitError) -> JSONResponse:
    logger.error("ConversationLimitError: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Server conversation store is full. Try again later."})


async def message_limit_handler(request: Request, exc: MessageLimitError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


async def embedding_error_handler(request: Request, exc: EmbeddingError) -> JSONResponse:
    logger.error("EmbeddingError: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "NLP embedding failed. Please try again."})


async def authentication_error_handler(request: Request, exc: AuthenticationError) -> JSONResponse:
    return JSONResponse(status_code=401, content={"detail": str(exc)}, headers={"WWW-Authenticate": "ApiKey"})


async def rate_limit_error_handler(request: Request, exc: RateLimitError) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": str(exc)}, headers={"Retry-After": "60"})
