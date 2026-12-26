"""Feature pipeline: assembly, train-only encoding, and artifact persistence.

Discipline (brief §251): every fitted component (the categorical encoder) is
fitted on the **training split only** and then applied unchanged to
validation and test. Fitted state is persisted to ``artifacts/preprocessing/``
with a manifest; feature matrices are persisted per split to
``artifacts/features/``. Label and scenario tables are never read here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from graphshield.features.account_features import compute_history_features
from graphshield.features.dictionary import FEATURE_COLUMNS, validate_feature_frame
from graphshield.features.graph_features import compute_shared_device_features
from graphshield.features.transaction_features import compute_transaction_features

# Raw categorical columns -> contract column "<name>_enc" produced by transform.
ENCODER_COLUMNS: tuple[str, ...] = ("channel", "merchant_size", "merchant_category")
_ENCODER_SUFFIX = "_enc"
_MATRIX_COLUMNS: tuple[str, ...] = ("transaction_id", "timestamp", *FEATURE_COLUMNS)


class CategoricalEncoder:
    """Label encoder fitted on one split; unseen categories map to -1."""

    def __init__(self, mappings: dict[str, dict[str, int]] | None = None) -> None:
        """Create an encoder, optionally from existing mappings."""
        self._mappings: dict[str, dict[str, int]] = mappings if mappings is not None else {}

    @property
    def mappings(self) -> dict[str, dict[str, int]]:
        """Copy of the fitted column -> category -> integer mappings."""
        return {column: dict(mapping) for column, mapping in self._mappings.items()}

    def fit(self, frame: pd.DataFrame, columns: tuple[str, ...]) -> CategoricalEncoder:
        """Learn category -> integer mappings from ``frame`` only."""
        self._mappings = {}
        for column in columns:
            values = frame[column].astype("string").fillna("")
            self._mappings[column] = {str(value): i for i, value in enumerate(sorted(values.unique()))}
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted mappings; unseen categories become -1."""
        out = frame.copy()
        for column, mapping in self._mappings.items():
            values = frame[column].astype("string").fillna("")
            encoded = values.map(mapping)
            out[column + _ENCODER_SUFFIX] = encoded.fillna(-1).astype("int64")
        return out

    def to_json(self) -> str:
        """Serialize the fitted mappings for persistence."""
        return json.dumps(self._mappings, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> CategoricalEncoder:
        """Rebuild an encoder from persisted JSON."""
        raw: dict[str, dict[str, int]] = json.loads(payload)
        return cls({column: dict(mapping) for column, mapping in raw.items()})


def load_transactions(dataset_dir: Path) -> pd.DataFrame:
    """Load the raw transactions table with a parsed UTC timestamp."""
    frame = pd.read_csv(dataset_dir / "raw" / "transactions.csv")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    return frame.rename(columns={"type": "tx_type"})


def _load_registry(dataset_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(dataset_dir / "raw" / f"{name}.csv")


def build_raw_feature_frame(dataset_dir: Path) -> pd.DataFrame:
    """Assemble the full (unencoded) feature frame for every transaction.

    Args:
        dataset_dir: Directory containing ``raw/`` tables.

    Returns:
        Frame indexed like the transactions table with audit columns
        (``transaction_id``, ``timestamp``), raw features, history features
        and the raw categorical columns the encoder consumes. No label or
        scenario data is read or emitted.
    """
    transactions = load_transactions(dataset_dir)
    accounts = _load_registry(dataset_dir, "accounts")
    devices = _load_registry(dataset_dir, "devices")
    merchants = _load_registry(dataset_dir, "merchants")

    raw = compute_transaction_features(transactions)
    history = compute_history_features(transactions, accounts, devices, merchants)
    shared = compute_shared_device_features(transactions)

    frame = pd.concat(
        [
            transactions[["transaction_id", "timestamp"]],
            transactions[["channel"]],
            raw,
            history,
            shared,
        ],
        axis=1,
    )
    return frame


def load_splits(dataset_dir: Path) -> pd.DataFrame:
    """Load the transaction split assignment table."""
    return pd.read_csv(dataset_dir / "splits" / "transaction_splits.csv")


def fit_and_encode(
    frame: pd.DataFrame,
    splits: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], CategoricalEncoder]:
    """Fit the encoder on the train split, then encode every split.

    Args:
        frame: Output of :func:`build_raw_feature_frame`.
        splits: Split assignment table (``transaction_id``, ``split``).

    Returns:
        Tuple of (mapping split name -> matrix with exactly the audit columns
        plus :data:`FEATURE_COLUMNS` in contract order, fitted encoder).
    """
    labelled = frame.merge(splits[["transaction_id", "split"]], on="transaction_id", how="inner")
    train = labelled[labelled["split"] == "train"]

    encoder = CategoricalEncoder().fit(train, ENCODER_COLUMNS)

    matrices: dict[str, pd.DataFrame] = {}
    for split_name, group in labelled.groupby("split"):
        encoded = encoder.transform(group)
        matrix = encoded[["transaction_id", "timestamp", *FEATURE_COLUMNS]].copy()
        matrices[str(split_name)] = matrix.reset_index(drop=True)
    return matrices, encoder


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_feature_artifacts(
    output_dir: Path,
    matrices: dict[str, pd.DataFrame],
    encoder: CategoricalEncoder,
) -> Path:
    """Persist per-split matrices, the fitted encoder and a manifest.

    Args:
        output_dir: ``artifacts/features`` target directory.
        matrices: Encoded matrices keyed by split name.
        encoder: Fitted encoder (saved alongside for reproducibility).

    Returns:
        Path to the written manifest.
    """
    features_dir = output_dir / "features"
    preprocessing_dir = output_dir / "preprocessing"
    features_dir.mkdir(parents=True, exist_ok=True)
    preprocessing_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict[str, Any]] = {}
    for split_name, matrix in sorted(matrices.items()):
        path = features_dir / f"{split_name}.csv"
        matrix.to_csv(path, index=False)
        files[split_name] = {"rows": int(len(matrix)), "sha256": _sha256(path)}

    encoder_path = preprocessing_dir / "encoders.json"
    encoder_path.write_text(encoder.to_json(), encoding="utf-8")

    manifest: dict[str, Any] = {
        "built_at": datetime.now(UTC).isoformat(),
        "columns": list(_MATRIX_COLUMNS),
        "feature_count": len(FEATURE_COLUMNS),
        "encoder": {"path": str(encoder_path), "sha256": _sha256(encoder_path)},
        "files": files,
    }
    manifest_path = features_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_matrix(features_dir: Path, split_name: str) -> pd.DataFrame:
    """Load a persisted per-split matrix."""
    frame = pd.read_csv(features_dir / f"{split_name}.csv")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601")
    return frame


def verify_artifacts(features_dir: Path) -> list[str]:
    """Recompute manifest hashes; return violations (empty when intact)."""
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"manifest missing: {manifest_path}"]
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for split_name, info in manifest["files"].items():
        path = features_dir / f"{split_name}.csv"
        if not path.exists():
            violations.append(f"matrix missing: {path}")
            continue
        digest = _sha256(path)
        if digest != info["sha256"]:
            violations.append(f"hash mismatch for {split_name}: {digest} != {info['sha256']}")
    return violations


def validate_matrices(matrices: dict[str, pd.DataFrame]) -> list[str]:
    """Run the feature-contract check over every split matrix."""
    violations: list[str] = []
    for split_name, matrix in sorted(matrices.items()):
        for violation in validate_feature_frame(matrix):
            violations.append(f"[{split_name}] {violation}")
    return violations
