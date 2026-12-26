"""Structured logging setup for GraphShield AI.

Provides one canonical way to configure application-wide logging so that
every entry point (scripts, tests, API) emits consistent output.

Example:
    >>> from graphshield.common.logging import configure_logging
    >>> configure_logging(level="INFO")
"""

from __future__ import annotations

import logging
import sys
from typing import TextIO

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Configure root logging for the application.

    Args:
        level: Log level name, e.g. ``"INFO"`` or ``"DEBUG"``.
        stream: Optional output stream (defaults to ``stderr``); mainly for tests.
    """
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root = logging.getLogger("graphshield")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
