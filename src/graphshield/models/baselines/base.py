"""Shared interface for baseline models (Phase 5).

Every baseline exposes the same three operations so the experiment runner
treats them identically:

* ``fit`` — learn from the training split only (plus an optional
  validation set used strictly for early stopping / monitoring, never for
  metric reporting).
* ``predict_proba`` — fraud scores in ``[0, 1]`` for any feature frame.
* ``save`` / ``load`` — persist fitted state next to the metrics bundle.

The feature frame columns are validated against the feature contract by
the caller; models receive exactly ``FEATURE_COLUMNS`` and nothing else,
so label columns can never leak through this interface.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.int64]


class BaselineModel(ABC):
    """Common protocol for all tabular baseline models."""

    name: str

    @abstractmethod
    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: IntArray,
        x_val: pd.DataFrame | None = None,
        y_val: IntArray | None = None,
    ) -> None:
        """Fit on the training split; validation split optional (early stop)."""

    @abstractmethod
    def predict_proba(self, frame: pd.DataFrame) -> FloatArray:
        """Fraud probability scores in ``[0, 1]``, row-aligned with ``frame``."""

    def save(self, directory: Path) -> Path:
        """Persist fitted state under ``directory``; returns the directory."""
        directory.mkdir(parents=True, exist_ok=True)
        self._save(directory)
        return directory

    @classmethod
    def load(cls, directory: Path) -> BaselineModel:
        """Reconstruct a fitted model from its persisted directory."""
        model = cls.__new__(cls)
        model._load(directory)
        return model

    @abstractmethod
    def _save(self, directory: Path) -> None:
        """Write model state into ``directory``."""

    @abstractmethod
    def _load(self, directory: Path) -> None:
        """Restore model state from ``directory``."""

    def state_json(self) -> dict[str, Any]:
        """Small JSON-serialisable description of fitted hyperparameters."""
        return {}


def load_baseline_config(path: Path) -> dict[str, Any]:
    """Load and lightly validate ``configs/baselines.json``."""
    with path.open(encoding="utf-8") as handle:
        config: dict[str, Any] = json.load(handle)
    for section in ("seed", "k_review", "rules", "xgboost", "mlp"):
        if section not in config:
            msg = f"baseline config missing section: {section}"
            raise ValueError(msg)
    return config


def feature_matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Select exactly the contract columns, in contract order."""
    missing = set(columns) - set(frame.columns)
    if missing:
        msg = f"frame missing feature columns: {sorted(missing)}"
        raise ValueError(msg)
    return frame.loc[:, list(columns)]
