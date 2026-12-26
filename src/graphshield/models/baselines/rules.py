"""Transparent rule baseline — a sanity floor, not a real model.

The score combines two documented heuristics from the feature contract:

1. **Burst velocity** — transactions from the source account in the last
   hour, capped at ``velocity_cap`` (default 5).
2. **Shared-device exposure** — distinct other accounts sharing any device
   the account has used, capped at ``shared_device_cap`` (default 3).

The final score is the mean of the two capped sub-signals in ``[0, 1]``
(so values like 0.5 are possible), which keeps PR-AUC meaningful while the
rule itself stays fully explainable: every flagged transaction can be
attributed to velocity, device sharing, or both. No training, no hidden
hyperparameters — only the two caps from the config.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from graphshield.models.baselines.base import BaselineModel, FloatArray, IntArray

VELOCITY_COLUMN = "acct_tx_count_1h"
SHARED_DEVICE_COLUMN = "acct_shared_device_count_hist"


class RuleBaseline(BaselineModel):
    """Velocity + shared-device heuristic scorer."""

    name = "rules"

    def __init__(self, velocity_cap: int = 5, shared_device_cap: int = 3) -> None:
        """Store the two documented caps."""
        self.velocity_cap = float(velocity_cap)
        self.shared_device_cap = float(shared_device_cap)

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: IntArray,
        x_val: pd.DataFrame | None = None,
        y_val: IntArray | None = None,
    ) -> None:
        """No-op: the rule baseline has nothing to learn."""
        del x_train, y_train, x_val, y_val

    def predict_proba(self, frame: pd.DataFrame) -> FloatArray:
        """Capped velocity + shared-device sub-signals, averaged."""
        velocity = np.clip(frame[VELOCITY_COLUMN].to_numpy(dtype=np.float64) / self.velocity_cap, 0.0, 1.0)
        shared = np.clip(
            frame[SHARED_DEVICE_COLUMN].to_numpy(dtype=np.float64) / self.shared_device_cap,
            0.0,
            1.0,
        )
        return (velocity + shared) / 2.0

    def _save(self, directory: Path) -> None:
        payload = {
            "velocity_cap": self.velocity_cap,
            "shared_device_cap": self.shared_device_cap,
        }
        (directory / "rules.json").write_text(json.dumps(payload), encoding="utf-8")

    def _load(self, directory: Path) -> None:
        payload = json.loads((directory / "rules.json").read_text(encoding="utf-8"))
        self.velocity_cap = float(payload["velocity_cap"])
        self.shared_device_cap = float(payload["shared_device_cap"])
