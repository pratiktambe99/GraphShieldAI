"""XGBoost tabular baseline.

Trained on the point-in-time feature matrices only. Class imbalance is
handled with ``scale_pos_weight`` (negative/positive ratio computed from
the training split — never from validation or test). Early stopping uses
the validation PR-AUC when a validation split is supplied.

All hyperparameters come from ``configs/baselines.json``; nothing is
hardcoded here beyond structural defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from graphshield.models.baselines.base import BaselineModel, FloatArray, IntArray

MODEL_FILE = "xgboost.json"


class XgbBaseline(BaselineModel):
    """XGBClassifier wrapper with train-only fitting discipline."""

    name = "xgboost"

    def __init__(self, params: dict[str, Any], seed: int = 42) -> None:
        """Store hyperparameters; the estimator is built in ``fit``."""
        self.params = dict(params)
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None
        self.scale_pos_weight: float = 1.0

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: IntArray,
        x_val: pd.DataFrame | None = None,
        y_val: IntArray | None = None,
    ) -> None:
        """Fit on the training split with optional validation early stopping."""
        n_positives = int(np.count_nonzero(y_train == 1))
        n_negatives = int(y_train.size - n_positives)
        self.scale_pos_weight = n_negatives / n_positives if n_positives else 1.0

        early_stopping_rounds = int(self.params.get("early_stopping_rounds", 50))
        has_val = x_val is not None and y_val is not None and int(np.count_nonzero(y_val == 1)) > 0
        constructor_kwargs: dict[str, Any] = {
            k: v for k, v in self.params.items() if k != "early_stopping_rounds"
        }
        if has_val:
            # Early stopping is only meaningful with an evaluation set.
            constructor_kwargs["early_stopping_rounds"] = early_stopping_rounds
        self.model = xgb.XGBClassifier(
            **constructor_kwargs,
            scale_pos_weight=self.scale_pos_weight,
            random_state=self.seed,
            n_jobs=2,
            eval_metric="aucpr",
        )
        if has_val and x_val is not None and y_val is not None:
            self.model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        else:
            self.model.fit(x_train, y_train, verbose=False)

    def predict_proba(self, frame: pd.DataFrame) -> FloatArray:
        """Fraud probabilities from the fitted estimator."""
        if self.model is None:
            msg = "model is not fitted"
            raise RuntimeError(msg)
        probabilities: Any = self.model.predict_proba(frame)
        return np.asarray(probabilities[:, 1], dtype=np.float64)

    def state_json(self) -> dict[str, Any]:
        """Fitted hyperparameters plus the imbalance weight used."""
        return {
            "params": {k: v for k, v in self.params.items()},
            "scale_pos_weight": self.scale_pos_weight,
            "seed": self.seed,
            "best_iteration": getattr(self.model, "best_iteration", None),
        }

    def _save(self, directory: Path) -> None:
        if self.model is None:
            msg = "cannot save an unfitted model"
            raise RuntimeError(msg)
        self.model.get_booster().save_model(str(directory / MODEL_FILE))
        (directory / "state.json").write_text(
            json.dumps(self.state_json(), indent=2, default=str), encoding="utf-8"
        )

    def _load(self, directory: Path) -> None:
        state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
        self.params = dict(state["params"])
        self.seed = int(state["seed"])
        self.scale_pos_weight = float(state["scale_pos_weight"])
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(directory / MODEL_FILE))
