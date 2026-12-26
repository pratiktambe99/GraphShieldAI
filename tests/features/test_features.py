"""Phase 4 tests: feature-contract compliance and leakage audits.

Exit gate for Phase 4 (brief §795-802):
- the matrix matches the declared contract exactly (no forbidden or
  undeclared columns),
- features never change when the future is removed or mutated (truncation
  and perturbation invariance, §269),
- windows are monotone and timestamps are consistent,
- encoders are fitted on the training split only,
- persisted artifacts round-trip with matching hashes.
"""

import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from graphshield.data.generator import generate_dataset
from graphshield.features import (
    AUDIT_COLUMNS,
    FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    CategoricalEncoder,
    build_raw_feature_frame,
    fit_and_encode,
    load_matrix,
    load_splits,
    save_feature_artifacts,
    validate_matrices,
    verify_artifacts,
)
from graphshield.features.pipeline import ENCODER_COLUMNS

_RAW_TABLES = ("transactions.csv", "accounts.csv", "devices.csv", "merchants.csv")


def small_config(**overrides: Any) -> dict[str, Any]:
    """Minimal valid generator config for fast tests."""
    config: dict[str, Any] = {
        "seed": 23,
        "start_date": "2025-01-01T00:00:00Z",
        "duration_days": 10,
        "n_customers": 100,
        "n_accounts": 150,
        "n_devices": 50,
        "n_merchants": 30,
        "n_transactions": 2000,
        "fraud_prevalence": 0.05,
        "fraud_scenario_weights": {
            "account_takeover": 0.2,
            "money_mule": 0.2,
            "rapid_layering": 0.2,
            "shared_device": 0.2,
            "suspicious_merchant": 0.2,
        },
        "transaction_type_probabilities": {"TRANSFER": 0.55, "PAYMENT": 0.45},
        "label_delay_hours": 24,
        "train_end_day": 6,
        "validation_end_day": 8,
        "write_parquet_when_available": False,
    }
    config.update(overrides)
    return config


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small generated dataset shared across these tests."""
    path = tmp_path_factory.mktemp("feature_dataset")
    generate_dataset(small_config(), path)
    return path


@pytest.fixture(scope="module")
def raw_frame(dataset: Path) -> pd.DataFrame:
    """The unencoded feature frame for the small dataset."""
    return build_raw_feature_frame(dataset)


@pytest.fixture(scope="module")
def matrices_and_encoder(
    dataset: Path, raw_frame: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], CategoricalEncoder]:
    """Encoded per-split matrices plus the train-fitted encoder."""
    splits = load_splits(dataset)
    return fit_and_encode(raw_frame, splits)


def _copy_raw(src: Path, dst: Path) -> None:
    """Copy the raw tables needed for feature building."""
    (dst / "raw").mkdir(parents=True, exist_ok=True)
    for name in _RAW_TABLES:
        shutil.copy(src / "raw" / name, dst / "raw" / name)


def _rows_upto(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Rows at or before the cutoff, deterministically ordered."""
    keep = frame[frame["timestamp"] <= cutoff].sort_values("transaction_id").reset_index(drop=True)
    return keep


# --- contract compliance --------------------------------------------------


def test_matrices_match_contract(
    matrices_and_encoder: tuple[dict[str, pd.DataFrame], CategoricalEncoder],
) -> None:
    """Every split matrix has exactly the contract columns in order."""
    matrices, _ = matrices_and_encoder
    assert validate_matrices(matrices) == []
    expected = ["transaction_id", "timestamp", *FEATURE_COLUMNS]
    for split_name, matrix in matrices.items():
        assert list(matrix.columns) == expected, split_name


def test_no_label_or_scenario_columns(
    matrices_and_encoder: tuple[dict[str, pd.DataFrame], CategoricalEncoder],
) -> None:
    """Forbidden label/scenario columns never appear in any split."""
    matrices, _ = matrices_and_encoder
    for split_name, matrix in matrices.items():
        leaked = FORBIDDEN_COLUMNS & set(matrix.columns)
        assert not leaked, f"{split_name} contains forbidden columns: {sorted(leaked)}"
        assert set(matrix.columns) - set(FEATURE_COLUMNS) <= AUDIT_COLUMNS


# --- leakage audits ---------------------------------------------------------


def test_truncation_invariance(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Removing all future events must not change any past feature value."""
    cutoff = pd.Timestamp("2025-01-06T00:00:00Z")
    trunc_dir = tmp_path_factory.mktemp("truncated")
    _copy_raw(dataset, trunc_dir)
    tx = pd.read_csv(trunc_dir / "raw" / "transactions.csv")
    ts = pd.to_datetime(tx["timestamp"], utc=True)
    tx[ts <= cutoff].to_csv(trunc_dir / "raw" / "transactions.csv", index=False)

    full = _rows_upto(build_raw_feature_frame(dataset), cutoff)
    truncated = _rows_upto(build_raw_feature_frame(trunc_dir), cutoff)

    feature_cols = [c for c in full.columns if c not in ("transaction_id",)]
    pd.testing.assert_frame_equal(
        full[feature_cols], truncated[feature_cols], check_dtype=False, obj="truncation"
    )
    assert len(truncated) > 0


def test_future_mutation_invariance(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Changing a future transaction's amount/device must not change past features."""
    cutoff = pd.Timestamp("2025-01-06T00:00:00Z")
    mut_dir = tmp_path_factory.mktemp("mutated")
    _copy_raw(dataset, mut_dir)
    tx_path = mut_dir / "raw" / "transactions.csv"
    tx = pd.read_csv(tx_path)
    ts = pd.to_datetime(tx["timestamp"], utc=True)
    future_idx = tx.index[ts > cutoff]
    assert len(future_idx) > 0
    victim = future_idx[0]
    tx.loc[victim, "amount"] = float(tx.loc[victim, "amount"]) * 7.0 + 1234.0
    other_device = tx.loc[(tx.index != victim) & tx["device_id"].notna(), "device_id"].iloc[0]
    tx.loc[victim, "device_id"] = other_device
    tx.to_csv(tx_path, index=False)

    full = _rows_upto(build_raw_feature_frame(dataset), cutoff)
    mutated = _rows_upto(build_raw_feature_frame(mut_dir), cutoff)

    feature_cols = [c for c in full.columns if c not in ("transaction_id",)]
    pd.testing.assert_frame_equal(
        full[feature_cols], mutated[feature_cols], check_dtype=False, obj="mutation"
    )


def test_window_monotonicity(raw_frame: pd.DataFrame) -> None:
    """Wider windows never contain fewer events; sentinels stay in range."""
    counts = raw_frame[["acct_tx_count_5m", "acct_tx_count_1h", "acct_tx_count_24h"]]
    assert (counts["acct_tx_count_5m"] <= counts["acct_tx_count_1h"]).all()
    assert (counts["acct_tx_count_1h"] <= counts["acct_tx_count_24h"]).all()
    assert (counts >= 0).all().all()
    assert (raw_frame["acct_in_share_24h"] >= -1.0).all()
    assert (raw_frame["acct_device_count_hist"] >= 0).all()


def test_account_age_consistency(dataset: Path, raw_frame: pd.DataFrame) -> None:
    """acct_age_days equals floor((t - opened_at) / day) for the source account."""
    accounts = pd.read_csv(dataset / "raw" / "accounts.csv")
    accounts["opened_at"] = pd.to_datetime(accounts["opened_at"], utc=True)
    transactions = pd.read_csv(dataset / "raw" / "transactions.csv")
    transactions["timestamp"] = pd.to_datetime(transactions["timestamp"], utc=True)
    merged = transactions.merge(accounts, left_on="source_account_id", right_on="account_id")
    expected = ((merged["timestamp"] - merged["opened_at"]).dt.total_seconds() // 86400).astype(int)
    actual = raw_frame.loc[merged.index, "acct_age_days"].astype(int)
    pd.testing.assert_series_equal(actual, expected, check_names=False)


def test_determinism(dataset: Path) -> None:
    """Building the frame twice yields identical values."""
    first = build_raw_feature_frame(dataset)
    second = build_raw_feature_frame(dataset)
    pd.testing.assert_frame_equal(first, second)


# --- preprocessing discipline ----------------------------------------------


def test_encoder_unseen_category_maps_to_minus_one() -> None:
    """Categories unseen during fit encode to -1 instead of failing."""
    train = pd.DataFrame(
        {
            "channel": ["CARD", "WEB"],
            "merchant_size": ["SMALL", "LARGE"],
            "merchant_category": ["food", "travel"],
        }
    )
    encoder = CategoricalEncoder().fit(train, ENCODER_COLUMNS)
    val = pd.DataFrame(
        {
            "channel": ["MOBILE_APP"],
            "merchant_size": ["LARGE"],
            "merchant_category": ["food"],
        }
    )
    out = encoder.transform(val)
    assert out["channel_enc"].iat[0] == -1  # unseen category
    assert out["merchant_size_enc"].iat[0] >= 0
    assert out["merchant_category_enc"].iat[0] >= 0


def test_encoder_fit_excludes_validation_categories(dataset: Path, raw_frame: pd.DataFrame) -> None:
    """The fitted encoder only knows categories present in the train split."""
    splits = load_splits(dataset)
    train_ids = set(splits.loc[splits["split"] == "train", "transaction_id"])
    train = raw_frame[raw_frame["transaction_id"].isin(train_ids)]
    encoder = CategoricalEncoder().fit(train, ENCODER_COLUMNS)
    for column, mapping in encoder.mappings.items():
        train_values = set(train[column].astype("string").fillna("").unique())
        assert set(mapping) == train_values, column


# --- artifact persistence ----------------------------------------------------


def test_artifact_roundtrip(
    tmp_path: Path, matrices_and_encoder: tuple[dict[str, pd.DataFrame], CategoricalEncoder]
) -> None:
    """Saved matrices and encoder reload with matching hashes and values."""
    matrices, encoder = matrices_and_encoder
    manifest = save_feature_artifacts(tmp_path, matrices, encoder)
    assert manifest.exists()
    assert verify_artifacts(tmp_path / "features") == []

    reloaded = CategoricalEncoder.from_json(
        (tmp_path / "preprocessing" / "encoders.json").read_text(encoding="utf-8")
    )
    assert reloaded.mappings == encoder.mappings

    loaded = load_matrix(tmp_path / "features", "train")
    pd.testing.assert_frame_equal(loaded, matrices["train"], check_dtype=False)
