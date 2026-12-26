"""Phase 3 tests: temporal graph construction and leakage prevention.

These tests are the exit gate for Phase 3: the graph must be deterministic
and point-in-time correct. They run on CPU regardless of GPU availability —
graph construction is pandas/torch bookkeeping, not training.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

torch: Any = pytest.importorskip("torch", reason="Phase 3 requires the 'graph' extra")

from graphshield.data.generator import generate_dataset  # noqa: E402
from graphshield.graph.builder import TemporalGraph, build_graph, temporal_subgraph  # noqa: E402
from graphshield.graph.schema import NODE_TYPES, RELATION_TYPES  # noqa: E402


def small_config(**overrides: Any) -> dict[str, Any]:
    """Minimal valid generator config for fast tests."""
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


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small generated dataset shared across these tests."""
    path = tmp_path_factory.mktemp("graph_dataset")
    generate_dataset(small_config(), path)
    return path


@pytest.fixture(scope="module")
def full_graph(dataset: Path) -> Any:
    """The full (no cutoff) temporal graph."""
    return build_graph(dataset)


def test_full_graph_contains_every_entity(dataset: Path, full_graph: Any) -> None:
    """With no cutoff, every dataset entity is a node and self-validation passes."""
    assert full_graph.validate() == []
    for node_type, spec in NODE_TYPES.items():
        rows = pd.read_csv(dataset / spec.source_file, usecols=[spec.id_column])
        assert full_graph.node_count(node_type) == len(rows), node_type


def test_every_declared_relation_present_with_reverse(full_graph: Any) -> None:
    """All declared relations exist, each with a materialised rev_ store."""
    stores = {(s, r, t) for s, r, t in full_graph.relation_stores()}
    for rel, decl in RELATION_TYPES.items():
        assert (decl.source_type, rel, decl.target_type) in stores
        assert (decl.target_type, f"rev_{rel}", decl.source_type) in stores


def test_point_in_time_cutoff_excludes_later_nodes(dataset: Path) -> None:
    """as_of mid-window: no node or edge observed after the cutoff.

    This is the core leakage-prevention property: a graph built as of day K
    must be indistinguishable from one built on day K with only the data that
    existed then.
    """
    cutoff = "2025-01-05T12:00:00Z"
    graph = build_graph(dataset, as_of=cutoff)
    assert graph.validate() == []

    cutoff_ts = pd.Timestamp(cutoff)
    # Transactions after the cutoff are absent.
    tx = pd.read_csv(dataset / "raw/transactions.csv", parse_dates=["timestamp"])
    future_ids = set(tx.loc[tx["timestamp"] > cutoff_ts, "transaction_id"].astype(str))
    assert future_ids, "test needs some future transactions"
    assert not future_ids & set(graph.mapping["transaction"])

    # Accounts opened after the cutoff are absent.
    accounts = pd.read_csv(dataset / "raw/accounts.csv", parse_dates=["opened_at"])
    future_accounts = set(accounts.loc[accounts["opened_at"] > cutoff_ts, "account_id"].astype(str))
    assert not future_accounts & set(graph.mapping["account"])

    # Devices/merchants appear only if used at or before the cutoff.
    edges = pd.read_csv(dataset / "processed/edges.csv", parse_dates=["timestamp"])
    edges = edges.dropna(subset=["timestamp"])
    observed_before = set(edges.loc[edges["timestamp"] <= cutoff_ts, "target_id"].astype(str))
    assert set(graph.mapping["device"]) <= observed_before
    assert set(graph.mapping["merchant"]) <= observed_before


def test_cutoff_graph_is_a_subset_of_full_graph(dataset: Path, full_graph: Any) -> None:
    """Monotonicity: widening the cutoff never removes earlier nodes."""
    early = build_graph(dataset, as_of="2025-01-03T00:00:00Z")
    for node_type in ("customer", "account", "transaction"):
        assert set(early.mapping[node_type]) <= set(full_graph.mapping[node_type])
    assert early.node_count("transaction") < full_graph.node_count("transaction")


def test_build_is_deterministic(dataset: Path) -> None:
    """Same dataset + cutoff → identical mapping and identical tensors."""
    a = build_graph(dataset, as_of="2025-01-05T12:00:00Z")
    b = build_graph(dataset, as_of="2025-01-05T12:00:00Z")
    assert a.mapping == b.mapping
    for store, _ in a.data.edge_items():
        ta = a.data[store]["edge_index"]
        tb = b.data[store]["edge_index"]
        assert torch.equal(ta, tb)


def test_save_reload_roundtrip(dataset: Path, tmp_path: Path) -> None:
    """Persisted graph reloads with identical mapping and edge structure."""
    graph = build_graph(dataset, as_of="2025-01-06T00:00:00Z")
    graph.save(tmp_path / "graph_artifact")
    loaded = TemporalGraph.load(tmp_path / "graph_artifact")
    assert loaded.as_of == graph.as_of
    assert loaded.mapping == graph.mapping
    assert loaded.validate() == []
    for store, _ in graph.data.edge_items():
        assert torch.equal(graph.data[store]["edge_index"], loaded.data[store]["edge_index"])


def test_seed_subgraph_respects_hop_limit(dataset: Path, full_graph: Any) -> None:
    """A 1-hop subgraph around seed transactions keeps only those seeds.

    Other transactions sit two hops away (tx → account → tx), so a 1-hop
    extraction must not leak them in.
    """
    seeds = full_graph.mapping["transaction"][:3]
    sub, mapping = temporal_subgraph(full_graph, seeds, max_hops=1)
    assert sorted(mapping["transaction"]) == sorted(seeds)
    assert sub["transaction"].num_nodes == len(seeds)


def test_subgraph_has_no_dangling_indices(dataset: Path, full_graph: Any) -> None:
    """Remapped subgraph edge indices are all in range."""
    seeds = full_graph.mapping["transaction"][:2]
    sub, mapping = temporal_subgraph(full_graph, seeds, max_hops=2)
    counts = {ntype: len(ids) for ntype, ids in mapping.items()}
    for store, _ in sub.edge_items():
        src, _rel, tgt = (str(part) for part in store)
        edge_index = sub[store]["edge_index"]
        if edge_index.numel():
            assert int(edge_index[0].max()) < counts[src]
            assert int(edge_index[1].max()) < counts[tgt]


def test_gpu_device_selection_is_optional(full_graph: Any) -> None:
    """Graph tensors are CPU by default; moving to GPU is a single call.

    Documented behaviour for Phase 6: construction stays on CPU for
    determinism; training moves tensors with ``.to(device)``.
    """
    store = next(iter(full_graph.data.edge_items()))[0]
    edge_index = full_graph.data[store]["edge_index"]
    assert edge_index.device.type == "cpu"
    if torch.cuda.is_available():
        assert edge_index.to("cuda").device.type == "cuda"
