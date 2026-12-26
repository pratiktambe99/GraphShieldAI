"""Unit tests for the graph schema contract (Phase 2)."""

from pathlib import Path
from typing import Any

import pytest

from graphshield.data.generator import generate_dataset
from graphshield.graph.schema import (
    NODE_TYPES,
    RELATION_TYPES,
    SchemaError,
    load_edges,
    validate_against_dataset,
)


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


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small generated dataset shared across these tests."""
    path = tmp_path_factory.mktemp("schema_dataset")
    generate_dataset(small_config(), path)
    return path


def test_generated_dataset_conforms_to_schema(generated: Path) -> None:
    """Zero violations on clean data — the contract matches the generator."""
    assert validate_against_dataset(generated) == []


def test_every_declared_relation_appears_in_data(generated: Path) -> None:
    """All five declared relation types are actually present in edges.csv."""
    edges = load_edges(generated)
    observed = set(edges["relation"])
    assert set(RELATION_TYPES) <= observed


def test_undeclared_relation_is_rejected(generated: Path, tmp_path: Path) -> None:
    """Negative case: an invented edge type must be flagged."""
    edges = load_edges(generated)
    edges.loc[0, "relation"] = "BEST_BUDDIES"
    (tmp_path / "processed").mkdir()
    edges.to_csv(tmp_path / "processed" / "edges.csv", index=False)
    # Symlink the rest of the dataset structure the validator needs.
    for sub in ["raw", "labels", "splits"]:
        target = tmp_path / sub
        if not target.exists():
            target.mkdir()
        for src in (generated / sub).glob("*.csv"):
            dst = target / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
    violations = validate_against_dataset(tmp_path)
    assert any("BEST_BUDDIES" in v for v in violations)


def test_dangling_edge_endpoint_is_rejected(generated: Path, tmp_path: Path) -> None:
    """Negative case: an edge pointing at a non-existent account must fail."""
    edges = load_edges(generated)
    owns = edges.index[edges["relation"] == "OWNS"][0]
    edges.loc[owns, "target_id"] = "ACC_GHOST"
    tmp_processed = tmp_path / "processed"
    tmp_processed.mkdir()
    edges.to_csv(tmp_processed / "edges.csv", index=False)
    for sub in ["raw", "labels", "splits"]:
        target = tmp_path / sub
        target.mkdir()
        for src in (generated / sub).glob("*.csv"):
            (target / src.name).write_bytes(src.read_bytes())
    violations = validate_against_dataset(tmp_path)
    assert any("ACC_GHOST" in v for v in violations)


def test_missing_edges_file_raises(tmp_path: Path) -> None:
    """Loading edges from a dataset without edges.csv raises SchemaError."""
    with pytest.raises(SchemaError):
        load_edges(tmp_path)


def test_node_types_cover_all_edge_source_and_target_types(generated: Path) -> None:
    """Every type used in edges.csv is a declared NODE_TYPE."""
    edges = load_edges(generated)
    used = set(edges["source_type"]) | set(edges["target_type"])
    assert used <= set(NODE_TYPES)
