"""
Structured logging configuration.
Call setup_logging() once at app startup.

Supports two modes:
  - Plain text (development): human-readable with timestamps
  - JSON (production): structured logs parseable by log aggregators
    (Datadog, CloudWatch, ELK, etc.)
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class _JSONFormatter(logging.Formatter):
    """Emit each log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level":     record.levelname,
            "logger":    record.name,
            "message":   record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # Include any extra fields attached to the record
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in logging.LogRecord.__dict__ and not k.startswith("_")
               and k not in ("args", "msg", "levelname", "name", "pathname",
                              "filename", "module", "exc_info", "exc_text",
                              "stack_info", "lineno", "funcName", "created",
                              "msecs", "relativeCreated", "thread", "threadName",
                              "processName", "process", "message", "taskName")
        }
        if extras:
            payload["extra"] = extras
        return json.dumps(payload, default=str)


class _PlainFormatter(logging.Formatter):
    FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    DATEFMT = "%Y-%m-%d %H:%M:%S"

    def __init__(self) -> None:
        super().__init__(fmt=self.FMT, datefmt=self.DATEFMT)


def setup_logging(level: str = "INFO", use_json: bool = False) -> None:
    """
    Configure root logger.  Call once at application startup.

    Args:
        level:    Log level string ("DEBUG", "INFO", "WARNING", "ERROR").
        use_json: If True, emit JSON-formatted logs.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JSONFormatter() if use_json else _PlainFormatter())

    root = logging.getLogger()
    root.setLevel(numeric_level)
    # Avoid duplicate handlers if called twice
    root.handlers.clear()
    root.addHandler(handler)

    # Quieten noisy third-party loggers
    for noisy in ("sentence_transformers", "transformers", "torch", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging configured: level=%s json=%s", level, use_json
    )
