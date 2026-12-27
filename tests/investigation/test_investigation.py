"""Phase 7 tests: the investigation layer's exit gate.

The brief's exit criterion is that an investigator can inspect *why* a
transaction was flagged without relying on fabricated explanation text.
These tests enforce that contract:

* every number in an evidence description must be re-derivable from the
  item's ``facts`` (anti-fabrication);
* evidence may only cite point-in-time facts (snapshot correctness);
* neighbourhood retrieval respects its bounds and is deterministic;
* the alert schema and review-status workflow behave as documented.

They run on CPU against a small generated dataset — no model training.
"""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from graphshield.data.generator import generate_dataset
from graphshield.graph.builder import build_graph
from graphshield.investigation import (
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    STATUS_CLEARED,
    STATUS_CONFIRMED_FRAUD,
    STATUS_IN_REVIEW,
    STATUS_NEW,
    AlertRecord,
    InvestigationContext,
    ReviewStore,
    extract_evidence,
    make_alert,
    retrieve_neighbourhood,
    risk_category,
    shared_device_partners,
    transfer_chain,
)

CUTOFF = "2025-01-06T00:00:00Z"  # start (2025-01-01) + train_end_day (6)

# Lenient thresholds so every rule can fire on the small dataset; the real
# production values live in configs/investigation.json.
EVIDENCE_CONFIG: dict[str, dict[str, Any]] = {
    "shared_device": {"min_accounts": 2, "severity": 0.9},
    "velocity": {"window_hours": 72, "min_transactions": 3, "severity": 0.7},
    "amount_spike": {"min_multiplier": 2.0, "min_history_transactions": 2, "severity": 0.6},
    "new_device": {"first_seen_days": 3, "severity": 0.5},
    "layering_chain": {"window_hours": 96, "min_hops": 1, "severity": 0.8},
    "cross_border_high_value": {"min_amount": 0.0, "severity": 0.4},
}


def small_config(**overrides: Any) -> dict[str, Any]:
    """Minimal valid generator config for fast tests (same shape as Phase 3)."""
    config: dict[str, Any] = {
        "seed": 11,
        "start_date": "2025-01-01T00:00:00Z",
        "duration_days": 10,
        "n_customers": 120,
        "n_accounts": 180,
        "n_devices": 60,
        "n_merchants": 40,
        "n_transactions": 1200,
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


def _ns(timestamp: str) -> int:
    """ISO timestamp to epoch nanoseconds (UTC)."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(nanoseconds=1))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small generated dataset shared across these tests."""
    path = tmp_path_factory.mktemp("investigation_dataset")
    generate_dataset(small_config(), path)
    return path


@pytest.fixture(scope="module")
def ctx_full(dataset: Path) -> InvestigationContext:
    """Context over the full (uncut) graph."""
    return InvestigationContext(build_graph(dataset), dataset)


@pytest.fixture(scope="module")
def ctx_cut(dataset: Path) -> InvestigationContext:
    """Context over the graph cut at the training window boundary."""
    return InvestigationContext(build_graph(dataset, as_of=CUTOFF), dataset)


@pytest.fixture(scope="module")
def transactions_csv(dataset: Path) -> pd.DataFrame:
    """Raw transactions for independent fact recomputation."""
    return pd.read_csv(dataset / "raw" / "transactions.csv")


@pytest.fixture(scope="module")
def edges_csv(dataset: Path) -> pd.DataFrame:
    """Raw edges for independent fact recomputation."""
    return pd.read_csv(dataset / "processed" / "edges.csv")


# -- point-in-time correctness ---------------------------------------------------


def test_future_transactions_have_no_rows(
    ctx_cut: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """A transaction after the cutoff simply does not exist for the context."""
    future = transactions_csv[transactions_csv["timestamp"] > CUTOFF]
    assert len(future) > 0, "test dataset must contain post-cutoff transactions"
    for tx_id in future["transaction_id"].astype(str).head(25):
        assert ctx_cut.transaction_row(tx_id) is None


def test_device_accounts_respect_until_bound(
    ctx_cut: InvestigationContext, edges_csv: pd.DataFrame, transactions_csv: pd.DataFrame
) -> None:
    """device_accounts matches an independent recomputation from raw edges.

    The independent count uses both edge sources the context is supposed to
    resolve: historical ``account USES_DEVICE`` (first_seen_at) and
    ``transaction USES_DEVICE`` (source account of the using transaction).
    """
    tx_account = dict(
        zip(
            transactions_csv["transaction_id"].astype(str),
            transactions_csv["source_account_id"].astype(str),
            strict=True,
        )
    )
    device_edges = edges_csv[edges_csv["relation"] == "USES_DEVICE"]
    # Pick the device with the most distinct accounts overall.
    counts = device_edges.groupby("target_id")["source_id"].nunique().sort_values(ascending=False)
    device_id = str(counts.index[0])
    device_rows = device_edges[device_edges["target_id"].astype(str) == device_id]

    until_ns = _ns(CUTOFF)
    expected: set[str] = set()
    for row in device_rows.itertuples(index=False):
        if pd.Timestamp(str(row.timestamp)) > pd.Timestamp(CUTOFF):
            continue
        if row.source_type == "account":
            expected.add(str(row.source_id))
        else:  # transaction edge -> resolve the initiating account
            expected.add(tx_account[str(row.source_id)])

    got = ctx_cut.device_accounts(device_id, until_ns=until_ns)
    assert {account_id for account_id, _, _ in got} == expected
    assert len(got) == len(expected), "each account appears exactly once"
    for _account_id, observed_ns, via in got:
        assert observed_ns is not None and observed_ns <= until_ns
        assert via in ("historical", "transaction")
    # Point-in-time monotonicity: an earlier bound can only see fewer accounts.
    earlier = ctx_cut.device_accounts(device_id, until_ns=until_ns - 86_400 * 10**9)
    assert len(earlier) <= len(got)


# -- evidence quality ------------------------------------------------------------


def _numbers_in(text: str) -> list[str]:
    """All numeric tokens in a string (integers and decimals)."""
    return re.findall(r"\d+(?:\.\d+)?", text)


def _traceable(description: str, facts: dict[str, Any]) -> bool:
    """True when every numeric token in ``description`` comes from ``facts``."""
    fact_strings = [str(value) for value in facts.values()]
    fact_numbers: set[float] = set()
    for value in facts.values():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            fact_numbers.add(float(value))
        else:
            with contextlib.suppress(TypeError, ValueError):
                fact_numbers.add(float(value))
    for token in _numbers_in(description):
        as_float = float(token)
        if any(as_float == number for number in fact_numbers):
            continue
        if any(token in fact_string for fact_string in fact_strings):
            continue
        return False
    return True


def test_evidence_numbers_traceable_to_facts(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """Anti-fabrication: every number in every description is in ``facts``.

    Runs over every transaction in the full graph with lenient thresholds so
    all six rules get a chance to fire.
    """
    fired_types: set[str] = set()
    checked = 0
    for tx_id in transactions_csv["transaction_id"].astype(str):
        items = extract_evidence(ctx_full, tx_id, EVIDENCE_CONFIG)
        for item in items:
            checked += 1
            fired_types.add(item.evidence_type)
            assert _traceable(item.description, item.facts), (
                f"untraceable number in {item.evidence_type} description: {item.description!r} "
                f"facts={item.facts!r}"
            )
            assert 0.0 <= item.severity <= 1.0
            assert item.provenance, "evidence must cite graph entities"
            for entry in item.provenance:
                assert entry["node_type"] and entry["node_id"]
    assert checked > 0, "at least one evidence item should fire on the small dataset"
    assert len(fired_types) >= 3, f"expected several rules to fire, got {sorted(fired_types)}"


def test_shared_device_evidence_matches_graph(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame, edges_csv: pd.DataFrame
) -> None:
    """A fired shared_device item cites exactly the right distinct-account count."""
    tx_account = dict(
        zip(
            transactions_csv["transaction_id"].astype(str),
            transactions_csv["source_account_id"].astype(str),
            strict=True,
        )
    )
    device_edges = edges_csv[edges_csv["relation"] == "USES_DEVICE"]

    checked = 0
    for tx_id in transactions_csv["transaction_id"].astype(str):
        row = ctx_full.transaction_row(tx_id)
        assert row is not None  # full graph sees everything
        device_id = row["device_id"]
        if device_id is None:
            continue
        items = extract_evidence(ctx_full, tx_id, {"shared_device": {"min_accounts": 2, "severity": 0.9}})
        if not items:
            continue
        item = items[0]
        assert item.evidence_type == "shared_device"
        # Independent recomputation: distinct accounts linked by any edge <= T.
        ts = row["timestamp_ns"]
        expected: set[str] = set()
        for edge in device_edges[device_edges["target_id"].astype(str) == str(device_id)].itertuples(
            index=False
        ):
            if _ns(str(edge.timestamp)) > ts:
                continue
            if edge.source_type == "account":
                expected.add(str(edge.source_id))
            else:
                expected.add(tx_account[str(edge.source_id)])
        assert item.facts["n_accounts"] == len(expected), tx_id
        assert str(len(expected)) in item.description
        checked += 1
        if checked >= 10:
            break
    assert checked > 0, "expected at least one shared_device item"


def test_evidence_ids_are_stable_and_distinct(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """Same facts -> same id; different types -> different ids."""
    tx_id = str(transactions_csv["transaction_id"].iloc[0])
    first = extract_evidence(ctx_full, tx_id, EVIDENCE_CONFIG)
    second = extract_evidence(ctx_full, tx_id, EVIDENCE_CONFIG)
    assert [item.evidence_id for item in first] == [item.evidence_id for item in second]
    types = [item.evidence_type for item in first]
    if len(types) >= 2:
        by_type = {item.evidence_type: item.evidence_id for item in first}
        assert len(set(by_type.values())) == len(types)


def test_extract_evidence_unknown_transaction(ctx_full: InvestigationContext) -> None:
    """An unknown transaction id yields no evidence, never an error."""
    assert extract_evidence(ctx_full, "TX_NOT_IN_GRAPH", EVIDENCE_CONFIG) == []


# -- neighbourhood and paths ------------------------------------------------------


def test_neighbourhood_caps_and_determinism(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """Bounded BFS: caps hold, ids exist, hop bound respected, runs are identical."""
    tx_id = str(transactions_csv["transaction_id"].iloc[0])
    mapping = ctx_full.graph.mapping
    first = retrieve_neighbourhood(ctx_full, tx_id, max_hops=2, max_nodes=15, max_per_type=5)
    second = retrieve_neighbourhood(ctx_full, tx_id, max_hops=2, max_nodes=15, max_per_type=5)
    assert first == second, "neighbourhood retrieval must be deterministic"
    assert len(first) <= 15
    per_type: dict[str, int] = {}
    for record in first:
        assert record.hop <= 2 and record.hop >= 1
        assert record.node_id in mapping[record.node_type], "cited node must exist in the snapshot"
        per_type[record.node_type] = per_type.get(record.node_type, 0) + 1
        assert per_type[record.node_type] <= 5
    assert any(record.hop == 2 for record in first), "2-hop retrieval should reach further entities"


def test_shared_device_partners_exclude_self(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """Partner paths never list the flagged transaction's own account first."""
    checked = 0
    for tx_id in transactions_csv["transaction_id"].astype(str).head(200):
        partners = shared_device_partners(ctx_full, tx_id, limit=5)
        row = ctx_full.transaction_row(tx_id)
        assert row is not None
        for path in partners:
            assert path.relation == "shared_device"
            assert path.entity_ids[0] == row["source_account_id"]
            assert path.entity_ids[2] != row["source_account_id"]
            assert path.hops == 2
        assert len(partners) <= 5
        if partners:
            checked += 1
    assert checked > 0


def test_transfer_chain_cites_snapshot_only(
    ctx_full: InvestigationContext, transactions_csv: pd.DataFrame
) -> None:
    """Chain entities all exist in the full graph; chains are ordered and bounded."""
    tx_ids = set(ctx_full.graph.mapping["transaction"])
    account_ids = set(ctx_full.graph.mapping["account"])
    checked = 0
    for tx_id in transactions_csv["transaction_id"].astype(str).head(300):
        chains = transfer_chain(ctx_full, tx_id, window_hours=96, max_depth=2, limit=3)
        for chain in chains:
            assert chain.relation == "transfer_chain"
            assert chain.hops >= 1 and chain.hops <= 2
            for entity in chain.entity_ids:
                assert entity in tx_ids or entity in account_ids
        assert len(chains) <= 3
        if chains:
            checked += 1
    assert checked > 0, "expected at least one transfer chain in the small dataset"


# -- alert schema and review workflow ---------------------------------------------


def test_risk_category_boundaries() -> None:
    """HIGH at threshold, MEDIUM at half threshold, LOW below."""
    assert risk_category(0.8, 0.5, 0.5) == RISK_HIGH
    assert risk_category(0.5, 0.5, 0.5) == RISK_HIGH  # >= threshold is HIGH
    assert risk_category(0.25, 0.5, 0.5) == RISK_MEDIUM
    assert risk_category(0.1, 0.5, 0.5) == RISK_LOW


def test_alert_schema_and_defaults() -> None:
    """make_alert produces a complete, deterministic, schema-valid record."""
    alert = make_alert(
        transaction_id="TX_0001",
        fraud_score=0.9,
        model_name="gnn_sage",
        threshold=0.5,
        medium_fraction=0.5,
        evidence=(),
        neighbours=(),
        created_at="2025-01-27T00:00:00+00:00",
    )
    assert alert.alert_id == "ALR_TX_0001"
    assert alert.risk_category == RISK_HIGH
    assert alert.requires_investigation is True
    assert alert.review_status == STATUS_NEW
    assert alert.model_version
    payload = alert.to_json()
    expected_keys = {
        "alert_id",
        "transaction_id",
        "fraud_score",
        "model_name",
        "model_version",
        "risk_category",
        "threshold",
        "requires_investigation",
        "evidence",
        "neighbours",
        "created_at",
        "review_status",
    }
    assert set(payload) == expected_keys
    json.dumps(payload)  # must be serialisable


def test_alert_without_evidence_is_allowed() -> None:
    """An alert with no fired rule is valid — silence is honest, fabrication is not."""
    alert: AlertRecord = make_alert(
        transaction_id="TX_0002",
        fraud_score=0.6,
        model_name="gnn_sage",
        threshold=0.5,
        medium_fraction=0.5,
        evidence=(),
        neighbours=(),
        created_at="2025-01-27T00:00:00+00:00",
    )
    assert alert.evidence == ()
    assert alert.to_json()["evidence"] == []


def test_review_store_transitions_and_persistence(tmp_path: Path) -> None:
    """The workflow state machine accepts legal moves and rejects the rest."""
    path = tmp_path / "review_status.json"
    store = ReviewStore(path)
    store.load()
    assert store.get("ALR_TX_0001") == STATUS_NEW

    store.set_status("ALR_TX_0001", STATUS_IN_REVIEW)
    store.set_status("ALR_TX_0001", STATUS_CONFIRMED_FRAUD)
    store.save()

    reloaded = ReviewStore(path)
    reloaded.load()
    assert reloaded.get("ALR_TX_0001") == STATUS_CONFIRMED_FRAUD

    with pytest.raises(ValueError, match="illegal transition"):
        reloaded.set_status("ALR_TX_0001", STATUS_IN_REVIEW)  # terminal state
    with pytest.raises(ValueError, match="illegal transition"):
        store.set_status("ALR_TX_0001", STATUS_CLEARED)
    with pytest.raises(ValueError, match="unknown review status"):
        store.set_status("ALR_TX_0001", "MAYBE")

    fresh = ReviewStore(path)
    fresh.load()
    with pytest.raises(ValueError, match="illegal transition"):
        fresh.set_status("ALR_TX_0002", STATUS_CLEARED)  # NEW -> CLEARED is illegal
    fresh.set_status("ALR_TX_0002", STATUS_IN_REVIEW)  # ... but NEW -> IN_REVIEW is legal
