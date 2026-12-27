"""Environment-driven backend settings.

Every path the API needs is resolved here so the app can run from any
working directory and be pointed at different datasets/artifacts without
code changes. Defaults match the repository layout (``data/generated``,
``artifacts/``, ``configs/``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",  # Vite dev server
    "http://127.0.0.1:5173",
)


@dataclass(frozen=True)
class BackendSettings:
    """Resolved paths and runtime options for the API process.

    Attributes:
        dataset_dir: generated dataset root (``raw/`` tables live inside).
        artifacts_dir: root of feature matrices, models and alerts.
        investigation_config: Phase 7 investigation config (rules, bands).
        generation_config: dataset generation config (snapshot cutoffs).
        log_level: log level for the structured application log.
        cors_origins: browser origins allowed to call the API.
        device: torch device for serving (``auto``/``cuda``/``cpu``).
    """

    dataset_dir: Path = Path("data/generated")
    artifacts_dir: Path = Path("artifacts")
    investigation_config: Path = Path("configs/investigation.json")
    generation_config: Path = Path("configs/dev.json")
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = _DEFAULT_CORS_ORIGINS
    device: str = "auto"

    @classmethod
    def from_env(cls) -> BackendSettings:
        """Build settings from ``GRAPHSHEILD_*`` environment variables."""
        origins = os.environ.get("GRAPHSHEILD_CORS_ORIGINS")
        return cls(
            dataset_dir=Path(os.environ.get("GRAPHSHEILD_DATASET_DIR", "data/generated")),
            artifacts_dir=Path(os.environ.get("GRAPHSHEILD_ARTIFACTS_DIR", "artifacts")),
            investigation_config=Path(
                os.environ.get("GRAPHSHEILD_INVESTIGATION_CONFIG", "configs/investigation.json")
            ),
            generation_config=Path(os.environ.get("GRAPHSHEILD_GENERATION_CONFIG", "configs/dev.json")),
            log_level=os.environ.get("GRAPHSHEILD_LOG_LEVEL", "INFO"),
            cors_origins=tuple(origin.strip() for origin in origins.split(",") if origin.strip())
            if origins
            else _DEFAULT_CORS_ORIGINS,
            device=os.environ.get("GRAPHSHEILD_DEVICE", "auto"),
        )
