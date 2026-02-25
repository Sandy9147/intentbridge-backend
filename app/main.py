"""
Context Collapse Detection System — FastAPI Backend
====================================================
Entry point: mounts all routers, registers middleware and exception handlers,
manages the NLP model lifecycle via async lifespan.

Middleware execution order
--------------------------
Starlette applies middleware in LIFO (last-added = outermost) order.
add_middleware() call order below is therefore intentional:

  add_middleware(APIKeyMiddleware)    → added first  → runs LAST  (innermost)
  add_middleware(RateLimitMiddleware) → added second → runs MIDDLE
  add_middleware(CORSMiddleware)      → added last   → runs FIRST (outermost)

This ensures CORS preflight OPTIONS requests receive Access-Control-* headers
before they ever reach the auth or rate-limit layers.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.exceptions import (
    ConversationLimitError,
    ConversationNotFoundError,
    EmbeddingError,
    MessageLimitError,
    AuthenticationError,
    RateLimitError,
    conversation_limit_handler,
    conversation_not_found_handler,
    embedding_error_handler,
    message_limit_handler,
    authentication_error_handler,
    rate_limit_error_handler,
)
from app.core.logging_config import setup_logging
from app.db.database import init_db
from app.middleware.auth import APIKeyMiddleware
from app.middleware.rate_limit import RateLimitMiddleware
from app.nlp.embedder import EmbedderSingleton
from app.routers import analysis, auth, conversation, health, export
from app.routers import websocket as ws_router
from app.routers.analysis import shutdown_executor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- STARTUP ---
    setup_logging(level=settings.LOG_LEVEL, use_json=settings.LOG_JSON)
    logger.info("Starting Context Collapse Detection System v1.0.0")

    # Initialise SQLite schema
    try:
        init_db()
    except Exception as e:
        logger.warning("SQLite init failed (continuing without persistence): %s", e)

    # Warm up NLP model
    try:
        logger.info("Loading NLP embedding model: %s", settings.EMBEDDING_MODEL)
        EmbedderSingleton.get()
        logger.info("NLP model ready.")
    except Exception as exc:
        logger.critical("STARTUP FAILED — NLP model load error: %s", exc, exc_info=True)
        raise RuntimeError(f"NLP model failed to load: {exc}") from exc

    logger.info("Frontend expected at: %s", settings.FRONTEND_URL)

    yield

    # ---- SHUTDOWN ---
    logger.info("Shutting down...")
    shutdown_executor()
    EmbedderSingleton.reset()
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="Context Collapse Detection API",
        description=(
            "Detects semantic ambiguity and context mismatch in conversations "
            "before misunderstandings occur. Includes real-time WebSocket analysis, "
            "conversation export, rate limiting, and optional API key auth."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ---- Middleware --------------------------------------------------------
    # IMPORTANT: Starlette applies middleware in LIFO order (last added = runs first).
    # Add innermost middleware FIRST, outermost (CORS) LAST.
    #
    # Execution order on every request:
    #   CORSMiddleware → RateLimitMiddleware → APIKeyMiddleware → route handler
    #
    # This guarantees CORS preflight OPTIONS responses always carry the required
    # Access-Control-* headers regardless of auth or rate-limit outcomes.

    # 1. Innermost: auth — added first, runs last
    app.add_middleware(APIKeyMiddleware)

    # 2. Middle: rate limiting — added second, runs middle
    app.add_middleware(RateLimitMiddleware)

    # 3. Outermost: CORS — added last, runs first on every request
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*", settings.API_KEY_HEADER],
    )

    # ---- Exception handlers -----------------------------------------------
    app.add_exception_handler(ConversationNotFoundError, conversation_not_found_handler)  # type: ignore
    app.add_exception_handler(ConversationLimitError,    conversation_limit_handler)       # type: ignore
    app.add_exception_handler(MessageLimitError,         message_limit_handler)            # type: ignore
    app.add_exception_handler(EmbeddingError,            embedding_error_handler)          # type: ignore
    app.add_exception_handler(AuthenticationError,       authentication_error_handler)     # type: ignore
    app.add_exception_handler(RateLimitError,            rate_limit_error_handler)         # type: ignore

    # ---- Routers ----------------------------------------------------------
    app.include_router(health.router,       prefix="/api/v1", tags=["Health"])
    app.include_router(auth.router,         prefix="/api/v1", tags=["Auth"])
    app.include_router(conversation.router, prefix="/api/v1", tags=["Conversation"])
    app.include_router(analysis.router,     prefix="/api/v1", tags=["Analysis"])
    app.include_router(export.router,       prefix="/api/v1", tags=["Export"])
    app.include_router(ws_router.router,    prefix="/api/v1", tags=["WebSocket"])

    return app


app = create_app()
