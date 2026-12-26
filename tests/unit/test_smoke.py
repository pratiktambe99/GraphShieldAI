"""Smoke tests for the Phase 0 repository skeleton.

These verify that the package is importable, the environment works, and the
quality toolchain is wired. They are replaced/extended as real modules land.
"""

from __future__ import annotations

import numpy
import pandas

import graphshield
from graphshield.common.logging import configure_logging


def test_package_importable() -> None:
    """The package imports and exposes a version."""
    assert graphshield.__version__ == "0.1.0"


def test_core_dependencies_present() -> None:
    """Core numeric dependencies import (version sanity check)."""
    assert numpy.__version__
    assert pandas.__version__


def test_configure_logging_runs() -> None:
    """configure_logging executes without error under a custom stream."""
    import io

    configure_logging(level="DEBUG", stream=io.StringIO())
