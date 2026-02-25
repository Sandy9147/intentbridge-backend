"""
In-Process Rate Limiter
========================
Sliding-window rate limiter keyed by client IP.
Uses a deque of timestamps per key — O(1) amortised per check.

Production note: replace with Redis-backed limiter for multi-process deploys.
"""

from __future__ import annotations
import logging
import threading
import time
from collections import defaultdict, deque
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from app.core.config import settings

logger = logging.getLogger(__name__)

_EXEMPT_PATHS = {"/docs", "/redoc", "/openapi.json", "/api/v1/health"}


class _SlidingWindowLimiter:
    """Thread-safe sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._windows: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_allowed(self, key: str) -> bool:
        """Return True if the request is within rate limit, False if exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            window = self._windows[key]
            # Remove timestamps outside the window
            while window and window[0] < cutoff:
                window.popleft()
            if len(window) >= self.max_requests:
                return False
            window.append(now)
            return True

    def remaining(self, key: str) -> int:
        """Return remaining requests in the current window for this key."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            window = self._windows[key]
            while window and window[0] < cutoff:
                window.popleft()
            return max(0, self.max_requests - len(window))

    def reset_key(self, key: str) -> None:
        """Clear rate limit state for a key (used in tests)."""
        with self._lock:
            self._windows.pop(key, None)


# Module-level limiter instance — shared across all requests
_http_limiter: _SlidingWindowLimiter | None = None
_limiter_lock = threading.Lock()


def get_http_limiter() -> _SlidingWindowLimiter | None:
    """Return limiter, or None if rate limiting is disabled."""
    global _http_limiter
    if settings.RATE_LIMIT_RPM <= 0:
        return None
    if _http_limiter is None:
        with _limiter_lock:
            if _http_limiter is None:
                _http_limiter = _SlidingWindowLimiter(
                    max_requests=settings.RATE_LIMIT_RPM,
                    window_seconds=60,
                )
    return _http_limiter


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    HTTP rate-limiting middleware.
    Keyed by client IP. Adds standard rate-limit headers to every response.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        limiter = get_http_limiter()
        if limiter is None:
            return await call_next(request)

        # Exempt system paths
        if request.url.path in _EXEMPT_PATHS:
            return await call_next(request)

        # WebSocket upgrades are not rate-limited here (WS limiter is separate)
        if request.headers.get("upgrade", "").lower() == "websocket":
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"

        if not limiter.is_allowed(client_ip):
            logger.warning("Rate limit exceeded: ip=%s path=%s", client_ip, request.url.path)
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Max {settings.RATE_LIMIT_RPM} requests/minute."},
                headers={"Retry-After": "60"},
            )

        response = await call_next(request)
        remaining = limiter.remaining(client_ip)
        response.headers["X-RateLimit-Limit"] = str(settings.RATE_LIMIT_RPM)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Window"] = "60"
        return response


class WebSocketRateLimiter:
    """
    Per-connection rate limiter for WebSocket messages.
    Each WS connection gets its own instance — no shared state needed.
    """

    def __init__(self) -> None:
        self._window: deque[float] = deque()
        self._max = settings.WS_RATE_LIMIT_RPM
        self._window_seconds = 60

    def is_allowed(self) -> bool:
        if self._max <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self._window_seconds
        while self._window and self._window[0] < cutoff:
            self._window.popleft()
        if len(self._window) >= self._max:
            return False
        self._window.append(now)
        return True
