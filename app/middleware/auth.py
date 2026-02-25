"""
API Key Authentication Middleware
==================================
Validates X-API-Key header on every non-exempt HTTP request.
WebSocket auth is handled separately via query param in the WS router.
If settings.API_KEY is empty string, auth is DISABLED (dev mode).

CORS preflight note
-------------------
Browser CORS preflight requests use the OPTIONS method and carry no
Authorization or API-Key headers — by design (RFC 7235 §4.2, Fetch spec).
These preflights MUST be passed through unauthenticated so that
CORSMiddleware can respond with the required Access-Control-* headers.
Without this exemption, browsers block every cross-origin request when
an API key is configured, because the preflight gets a 401 with no
CORS headers and the browser treats the entire request as forbidden.
"""

from __future__ import annotations
import logging
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from app.core.auth_tokens import verify_token
from app.core.config import settings

logger = logging.getLogger(__name__)

_EXEMPT_PATHS = {
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/v1/health",
    "/api/v1/login",
    "/api/v1/register",
}


def _extract_bearer_token(auth_header: str | None) -> str | None:
    raw = (auth_header or "").strip()
    if not raw.lower().startswith("bearer "):
        return None
    token = raw[7:].strip()
    return token or None


class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        # Always pass through exempt paths (docs, health)
        if request.url.path in _EXEMPT_PATHS:
            return await call_next(request)

        # Pass through WebSocket upgrade requests — WS auth is handled
        # inside the websocket router via ?api_key= query parameter.
        if request.headers.get("upgrade", "").lower() == "websocket":
            return await call_next(request)

        # Pass through CORS preflight OPTIONS requests.
        # Browsers send OPTIONS with no auth headers before every cross-origin
        # request. CORSMiddleware must respond to these — blocking them here
        # causes the browser to reject all subsequent POST/GET requests.
        if request.method == "OPTIONS":
            return await call_next(request)

        # Bearer token path (preferred for app authentication)
        bearer = _extract_bearer_token(request.headers.get("Authorization"))
        if bearer and verify_token(bearer):
            return await call_next(request)

        # API key path (for service or admin usage)
        client_key = request.headers.get(settings.API_KEY_HEADER, "")
        if settings.API_KEY and client_key == settings.API_KEY:
            return await call_next(request)

        # If API key auth is disabled and no bearer token was provided,
        # keep legacy behavior and allow requests.
        if not settings.API_KEY:
            return await call_next(request)

        if client_key != settings.API_KEY:
            logger.warning(
                "Auth failure: path=%s method=%s ip=%s",
                request.url.path,
                request.method,
                request.client.host if request.client else "?",
            )
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key."},
                headers={"WWW-Authenticate": "ApiKey"},
            )
        return await call_next(request)


def verify_ws_api_key(api_key: str | None) -> bool:
    """Check API key for WebSocket connections (passed as ?api_key= query param)."""
    if not settings.API_KEY:
        return True
    return api_key == settings.API_KEY


def verify_auth_token(token: str | None) -> bool:
    """Check bearer token for HTTP/WS auth."""
    if not token:
        return False
    return verify_token(token) is not None
