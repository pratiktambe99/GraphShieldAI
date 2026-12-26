"""Unit tests for the dataset validator (brief §6 acceptance checks)."""

from pathlib import Path
from typing import Any

import pandas as pd

from graphshield.data.generator import generate_dataset
from graphshield.data.validator import validate_dataset


def small_config() -> dict[str, Any]:
    """Minimal valid config for fast tests."""
    return {
        "seed": 7,
        "start_date": "2025-01-01T00:00:00Z",
        "duration_days": 10,
        "n_customers": 100,
        "n_accounts": 150,
        "n_devices": 50,
        "n_merchants": 40,
        "n_transactions": 1000,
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


def test_validator_passes_on_clean_generated_dataset(tmp_path: Path) -> None:
    """A freshly generated dataset passes every acceptance check."""
    generate_dataset(small_config(), tmp_path)
    result = validate_dataset(tmp_path)
    failures = [(c.name, c.detail) for c in result.failures]
    assert result.passed, f"unexpected failures: {failures}"
    assert result.stats["rows"]["transactions"] == 1000


def test_validator_detects_duplicate_transaction_ids(tmp_path: Path) -> None:
    """Negative case: a duplicated transaction id must be flagged."""
    generate_dataset(small_config(), tmp_path)
    tx_path = tmp_path / "raw" / "transactions.csv"
    tx = pd.read_csv(tx_path)
    ids: list[str] = tx["transaction_id"].astype(str).tolist()
    ids[1] = ids[0]
    tx["transaction_id"] = ids
    tx.to_csv(tx_path, index=False)

    result = validate_dataset(tmp_path)
    failed = {c.name for c in result.failures}
    assert "unique_transactions_ids" in failed


def test_validator_detects_dangling_foreign_key(tmp_path: Path) -> None:
    """Negative case: a transaction referencing an unknown account must be flagged."""
    generate_dataset(small_config(), tmp_path)
    tx_path = tmp_path / "raw" / "transactions.csv"
    tx = pd.read_csv(tx_path)
    sources: list[str] = tx["source_account_id"].astype(str).tolist()
    sources[0] = "ACC_NOT_EXIST"
    tx["source_account_id"] = sources
    tx.to_csv(tx_path, index=False)

    result = validate_dataset(tmp_path)
    failed = {c.name for c in result.failures}
    assert "transactions_reference_accounts" in failed


def test_validator_detects_leaked_label_column(tmp_path: Path) -> None:
    """Negative case: an is_fraud column merged into features must be flagged."""
    generate_dataset(small_config(), tmp_path)
    tx_path = tmp_path / "raw" / "transactions.csv"
    tx = pd.read_csv(tx_path)
    tx["is_fraud"] = 0
    tx.to_csv(tx_path, index=False)

    result = validate_dataset(tmp_path)
    failed = {c.name for c in result.failures}
    assert "no_labels_in_transaction_features" in failed


def test_validator_missing_files_fails_fast(tmp_path: Path) -> None:
    """An empty directory fails with files_present and does not crash."""
    result = validate_dataset(tmp_path)
    assert not result.passed
    assert result.checks[0].name == "files_present"
