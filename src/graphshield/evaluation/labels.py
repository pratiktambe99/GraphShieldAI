"""Label loading and joining for evaluation only.

Labels live in ``labels/fraud_scenario_ground_truth.csv`` and are joined to
feature matrices by ``transaction_id`` **only at evaluation time**. Nothing
in this module may be imported by feature code — the feature pipeline never
sees these columns (brief §226/§263).

A transaction is fraud (``1``) when its id appears in the ground-truth file;
every other transaction is non-fraud (``0``). The scenario and group columns
are kept for per-scenario breakdowns, never as model inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

LABELS_FILE = Path("labels") / "fraud_scenario_ground_truth.csv"
LABEL_COLUMN = "is_fraud"
SCENARIO_COLUMN = "fraud_scenario"
GROUP_COLUMN = "scenario_group_id"


def load_ground_truth(dataset_dir: Path) -> pd.DataFrame:
    """Load the fraud ground-truth table, validated for shape and dtypes."""
    path = dataset_dir / LABELS_FILE
    if not path.exists():
        msg = f"ground-truth labels not found: {path}"
        raise FileNotFoundError(msg)
    frame = pd.read_csv(path)
    missing = {"transaction_id", SCENARIO_COLUMN, GROUP_COLUMN} - set(frame.columns)
    if missing:
        msg = f"ground-truth file missing columns: {sorted(missing)}"
        raise ValueError(msg)
    if frame["transaction_id"].duplicated().any():
        msg = "ground-truth file contains duplicate transaction_id rows"
        raise ValueError(msg)
    return frame


def attach_labels(matrix: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``matrix`` with ``is_fraud`` and scenario columns.

    The result is for evaluation only. Callers must strip the label columns
    before anything reaches a model's feature matrix.
    """
    fraud_ids = set(ground_truth["transaction_id"])
    out = matrix.copy()
    out[LABEL_COLUMN] = out["transaction_id"].isin(fraud_ids).astype(np.int64)
    scenario = ground_truth.set_index("transaction_id")
    out[SCENARIO_COLUMN] = out["transaction_id"].map(scenario[SCENARIO_COLUMN])
    out[GROUP_COLUMN] = out["transaction_id"].map(scenario[GROUP_COLUMN])
    return out


def label_array(frame: pd.DataFrame) -> NDArray[np.int64]:
    """Integer label vector from an evaluation frame."""
    if LABEL_COLUMN not in frame.columns:
        msg = f"frame has no '{LABEL_COLUMN}' column; call attach_labels first"
        raise ValueError(msg)
    return frame[LABEL_COLUMN].to_numpy(dtype=np.int64)


def scenario_array(frame: pd.DataFrame) -> NDArray[np.object_]:
    """Per-row fraud scenario (empty string for non-fraud rows)."""
    return frame.get(SCENARIO_COLUMN, pd.Series("", index=frame.index)).fillna("").to_numpy(dtype=object)
