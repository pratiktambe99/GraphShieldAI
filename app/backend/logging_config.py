"""Structured JSON logging for the API (brief §390).

The library layer logs through the ``graphshield`` logger tree in plain
text; the serving layer reconfigures that tree so every log line is one
JSON object on stdout — the format container platforms (and ``docker
logs``) expect. Stack traces stay server-side; they are never returned to
API clients.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Render each record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as ``{"timestamp", "level", "logger", "message", ...}``."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Point the ``graphshield`` logger tree at a stdout JSON handler.

    Replaces any previously attached handlers so repeated calls (tests,
    reloads) never duplicate log lines.
    """
    logger = logging.getLogger("graphshield")
    logger.setLevel(level.upper())
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.propagate = False
