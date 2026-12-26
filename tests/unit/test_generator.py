"""Unit tests for the migrated synthetic data generator."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from graphshield.data.config import validate_config
from graphshield.data.generator import generate_dataset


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


def test_generator_outputs_expected_counts_and_separate_labels(tmp_path: Path) -> None:
    """Transaction/label counts match and labels stay in separate files."""
    summary = generate_dataset(small_config(), tmp_path)
    transactions = pd.read_csv(tmp_path / "raw" / "transactions.csv")
    labels = pd.read_csv(tmp_path / "labels" / "transaction_labels.csv")
    truth = pd.read_csv(tmp_path / "labels" / "fraud_scenario_ground_truth.csv")

    assert len(transactions) == 1000
    assert len(labels) == 1000
    assert int(labels["is_fraud"].sum()) == 50
    assert len(truth) == 50
    assert "is_fraud" not in transactions.columns
    assert "fraud_scenario" not in transactions.columns
    assert summary["counts"]["transactions"] == 1000


def test_transfer_and_payment_destinations_are_consistent(tmp_path: Path) -> None:
    """TRANSFER rows carry a destination account; PAYMENT rows carry a merchant."""
    generate_dataset(small_config(), tmp_path)
    tx = pd.read_csv(tmp_path / "raw" / "transactions.csv")
    transfers = tx[tx["type"] == "TRANSFER"]
    payments = tx[tx["type"] == "PAYMENT"]
    assert transfers["destination_account_id"].notna().all()
    assert transfers["merchant_id"].isna().all()
    assert payments["merchant_id"].notna().all()
    assert payments["destination_account_id"].isna().all()


def test_splits_are_chronological_and_complete(tmp_path: Path) -> None:
    """Every transaction has exactly one split; ranks never go backwards in time."""
    generate_dataset(small_config(), tmp_path)
    tx = pd.read_csv(tmp_path / "raw" / "transactions.csv")
    splits = pd.read_csv(tmp_path / "splits" / "transaction_splits.csv")
    joined = tx[["transaction_id", "timestamp"]].merge(splits, on="transaction_id", validate="one_to_one")
    assert len(joined) == len(tx)
    assert set(joined["split"]) == {"train", "validation", "test"}
    ordered = joined.sort_values("timestamp")
    rank = ordered["split"].map({"train": 0, "validation": 1, "test": 2}).to_numpy()
    assert (rank[1:] >= rank[:-1]).all()


def test_generation_is_reproducible_for_same_seed(tmp_path: Path) -> None:
    """Same config and seed produce byte-identical transaction features."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    generate_dataset(small_config(), first)
    generate_dataset(small_config(), second)
    first_tx = pd.read_csv(first / "raw" / "transactions.csv")
    second_tx = pd.read_csv(second / "raw" / "transactions.csv")
    pd.testing.assert_frame_equal(first_tx, second_tx)


def test_graph_edges_contain_account_device_relationships(tmp_path: Path) -> None:
    """edges.csv contains typed USES_DEVICE edges from accounts and transactions."""
    generate_dataset(small_config(), tmp_path)
    edges = pd.read_csv(tmp_path / "processed" / "edges.csv")
    observed = edges[edges["relation"] == "USES_DEVICE"]
    assert len(observed) > 0
    assert set(observed["source_type"]) == {"account", "transaction"}
    assert set(observed["target_type"]) == {"device"}


def test_edges_contain_no_label_or_scenario_columns(tmp_path: Path) -> None:
    """Ground-truth fields never appear in the edge table (leakage guard)."""
    generate_dataset(small_config(), tmp_path)
    edges = pd.read_csv(tmp_path / "processed" / "edges.csv")
    forbidden = {"is_fraud", "fraud_scenario", "scenario_group_id", "_is_fraud", "_scenario", "_group_id"}
    assert not (forbidden & set(edges.columns))


def test_customer_created_at_matches_tenure(tmp_path: Path) -> None:
    """Migration fix: created_at is derived from the same draw as tenure_days."""
    config = small_config()
    generate_dataset(config, tmp_path)
    customers = pd.read_csv(tmp_path / "raw" / "customers.csv")
    start = pd.Timestamp(config["start_date"])
    expected = start - pd.to_timedelta(customers["customer_tenure_days"], unit="D")
    actual = pd.to_datetime(customers["created_at"], utc=True)
    pd.testing.assert_series_equal(actual, expected, check_names=False)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda c: c.update(n_accounts=1), id="accounts_below_two"),
        pytest.param(lambda c: c.update(fraud_prevalence=0.9), id="prevalence_above_half"),
        pytest.param(
            lambda c: c.update(transaction_type_probabilities={"TRANSFER": 0.5, "PAYMENT": 0.6}),
            id="probs_not_one",
        ),
        pytest.param(lambda c: c.update(train_end_day=9, validation_end_day=8), id="split_order_inverted"),
        pytest.param(lambda c: c["fraud_scenario_weights"].pop("money_mule"), id="missing_scenario"),
    ],
)
def test_config_validation_rejects_bad_configs(mutate: Any) -> None:
    """Invalid configs raise ValueError before any generation happens."""
    config = small_config()
    mutate(config)
    with pytest.raises((ValueError, KeyError)):
        validate_config(config)
