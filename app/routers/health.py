"""Health check endpoints."""

import time
from fastapi import APIRouter
from app.nlp.embedder import EmbedderSingleton
from app.schemas.models import HealthResponse

router = APIRouter()
_start_time = time.monotonic()


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health() -> HealthResponse:
    """Returns 200 with model status. Use for load-balancer health probes."""
    return HealthResponse(
        status="ok",
        model_loaded=EmbedderSingleton.is_loaded(),
        version="1.0.0",
        uptime_seconds=round(time.monotonic() - _start_time, 2),
    )
