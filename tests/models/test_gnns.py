"""Phase 6 tests: GNN dataset assembly, architectures, training determinism.

Runs on CPU regardless of GPU availability and on a small generated dataset
(same ``small_config`` pattern as the Phase 3 graph tests) so the whole suite
stays fast and exact-determinism assertions are meaningful.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch: Any = pytest.importorskip("torch", reason="Phase 6 requires the 'graph' extra")
pytest.importorskip("torch_geometric", reason="Phase 6 requires the 'graph' extra")

from graphshield.data.generator import generate_dataset  # noqa: E402
from graphshield.features import FEATURE_COLUMNS  # noqa: E402
from graphshield.graph.builder import build_graph  # noqa: E402
from graphshield.models.gnn import (  # noqa: E402
    GnnModel,
    GnnTrainConfig,
    HeteroSAGEClassifier,
    build_bundle,
    build_model,
    degree_features,
    fit_standardiser,
    forward_stores,
    remove_device_stores,
    score_bundle,
    snapshot_cutoffs,
    train_gnn,
)


def small_config(**overrides: Any) -> dict[str, Any]:
    """Minimal valid generator config for fast tests (Phase 3 pattern)."""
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
    path = tmp_path_factory.mktemp("gnn_dataset")
    generate_dataset(small_config(), path)
    return path


@pytest.fixture(scope="module")
def full_graph(dataset: Path) -> Any:
    """The full (no cutoff) temporal graph."""
    return build_graph(dataset)


def split_frame(graph: Any, split: str, seed: int = 7) -> pd.DataFrame:
    """A synthetic feature frame over a slice of the graph's transactions.

    Mirrors the contract of ``load_matrix`` output (``transaction_id`` + the
    FEATURE_COLUMNS) without needing Phase 4 artefacts.
    """
    ids = graph.mapping["transaction"]
    rng = np.random.default_rng(seed)
    take = max(8, len(ids) // 4)
    if split == "all":
        chosen = ids
    elif split == "validation":
        chosen = ids[take : 2 * take]
    else:
        chosen = ids[:take]
    frame = pd.DataFrame({"transaction_id": chosen})
    for column in FEATURE_COLUMNS:
        frame[column] = rng.normal(size=len(chosen))
    return frame


def toy_bundle(graph: Any, split: str = "all", **overrides: Any) -> Any:
    """A small bundle with random labels for training-loop tests."""
    frame = split_frame(graph, split)
    rng = np.random.default_rng(3)
    y = (rng.random(len(frame)) < 0.1).astype(np.int64)
    y[:2] = 1  # guarantee positives
    return build_bundle(split, graph, frame, FEATURE_COLUMNS, y=y)


# --- Snapshot / leakage ----------------------------------------------------


def test_snapshot_cutoffs_follow_split_boundaries() -> None:
    """Cutoffs are start_date + train_end_day / validation_end_day."""
    cutoffs = snapshot_cutoffs(small_config())
    assert cutoffs["train"] == "2025-01-07T00:00:00+00:00"
    assert cutoffs["validation"] == "2025-01-09T00:00:00+00:00"
    assert cutoffs["test"] == ""


def test_train_snapshot_excludes_later_split_transactions(dataset: Path) -> None:
    """The training snapshot must not contain validation/test transactions."""
    cutoffs = snapshot_cutoffs(small_config())
    train_graph = build_graph(dataset, as_of=cutoffs["train"])
    tx = pd.read_csv(dataset / "raw/transactions.csv", parse_dates=["timestamp"])
    later = set(tx.loc[tx["timestamp"] > pd.Timestamp(cutoffs["train"]), "transaction_id"].astype(str))
    assert later, "small dataset needs transactions after the train cutoff"
    assert not later & set(train_graph.mapping["transaction"])


# --- Bundle assembly --------------------------------------------------------


def test_seed_indices_align_with_mapping(full_graph: Any) -> None:
    """Seed row i is exactly the graph node of transaction_ids[i]."""
    bundle = toy_bundle(full_graph)
    mapping = full_graph.mapping["transaction"]
    indices = bundle.seed_indices.numpy()
    assert len(indices) == len(bundle.transaction_ids)
    for row, tx_id in enumerate(bundle.transaction_ids[:5]):
        assert mapping[int(indices[row])] == tx_id


def test_bundle_features_have_expected_widths(full_graph: Any) -> None:
    """Transaction width = degree cols + contract cols; others = degree cols."""
    bundle = toy_bundle(full_graph)
    degree_width = degree_features(full_graph.data)["transaction"].shape[1]
    assert bundle.x["transaction"].shape[1] == degree_width + len(FEATURE_COLUMNS)
    for ntype, tensor in bundle.x.items():
        assert tensor.shape[0] == full_graph.data[ntype].num_nodes
        if ntype != "transaction":
            assert tensor.shape[1] == degree_features(full_graph.data)[ntype].shape[1]


def test_degree_features_are_deterministic(full_graph: Any) -> None:
    """Same graph → identical degree tensors (reproducibility)."""
    first = degree_features(full_graph.data)
    second = degree_features(full_graph.data)
    for ntype in first:
        assert torch.equal(first[ntype], second[ntype])


def test_bundle_rejects_unknown_seed_transactions(full_graph: Any) -> None:
    """A seed missing from the snapshot fails loudly (no silent misalignment)."""
    frame = split_frame(full_graph, "all")
    frame.loc[0, "transaction_id"] = "TX_NOT_IN_GRAPH"
    with pytest.raises(KeyError, match="missing from snapshot"):
        build_bundle("test", full_graph, frame, FEATURE_COLUMNS)


def test_standardiser_is_train_only(full_graph: Any) -> None:
    """fit_standardiser uses the frame it is given; zero-variance → std 1."""
    frame = split_frame(full_graph, "all")
    mean, std = fit_standardiser(frame, FEATURE_COLUMNS)
    assert mean.shape == (len(FEATURE_COLUMNS),)
    assert np.all(std >= 1e-8)


# --- Ablation ---------------------------------------------------------------


def test_remove_device_stores_drops_all_device_relations(full_graph: Any) -> None:
    """No USES_DEVICE store (forward or rev_) survives the ablation filter."""
    stripped = remove_device_stores(full_graph.data)
    remaining = forward_stores(stripped)
    assert all(rel != "USES_DEVICE" for _s, rel, _t in remaining)
    assert len(remaining) == len(forward_stores(full_graph.data)) - 2  # tx→device + account→device


def test_ablation_bundle_trains(full_graph: Any) -> None:
    """The device-free graph still yields a trainable bundle (isolated devices)."""
    bundle = toy_bundle(full_graph)
    stripped = remove_device_stores(full_graph.data)
    frame = split_frame(full_graph, "all")
    y = bundle.y
    assert y is not None
    ablated = build_bundle("train", full_graph, frame, FEATURE_COLUMNS, y=y, data=stripped)
    assert ablated.x["device"].shape[1] == 0
    model = build_model(
        "HeteroSAGEClassifier",
        in_dims={nt: int(t.shape[1]) for nt, t in ablated.x.items()},
        stores=sorted((str(s), str(r), str(t)) for (s, r, t), _ in ablated.data.edge_items()),
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
    )
    logits = model(ablated.data, ablated.x)
    assert logits.shape == (full_graph.data["transaction"].num_nodes,)


# --- Architectures ----------------------------------------------------------


@pytest.mark.parametrize("class_name", ["HeteroSAGEClassifier", "RGCNClassifier"])
def test_forward_shape_and_finiteness(full_graph: Any, class_name: str) -> None:
    """Both architectures emit one finite logit per transaction node."""
    bundle = toy_bundle(full_graph)
    stores = sorted((str(s), str(r), str(t)) for (s, r, t), _ in bundle.data.edge_items())
    model = build_model(
        class_name,
        in_dims={nt: int(t.shape[1]) for nt, t in bundle.x.items()},
        stores=stores,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
    )
    model.eval()
    with torch.no_grad():
        logits = model(bundle.data, bundle.x)
    assert logits.shape == (full_graph.data["transaction"].num_nodes,)
    assert torch.isfinite(logits).all()


def test_save_load_roundtrip_preserves_scores(full_graph: Any, tmp_path: Path) -> None:
    """A reloaded model reproduces identical scores (CPU)."""
    bundle = toy_bundle(full_graph)
    stores = sorted((str(s), str(r), str(t)) for (s, r, t), _ in bundle.data.edge_items())
    model = build_model(
        "RGCNClassifier",
        in_dims={nt: int(t.shape[1]) for nt, t in bundle.x.items()},
        stores=stores,
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
    )
    model.eval()
    with torch.no_grad():
        before = score_bundle(model, bundle)
    model.save(tmp_path / "rgcn")
    loaded = GnnModel.load(tmp_path / "rgcn")
    with torch.no_grad():
        after = score_bundle(loaded, bundle)
    assert np.allclose(before, after, atol=1e-6)


# --- Training loop ----------------------------------------------------------


def test_training_is_deterministic_on_cpu(full_graph: Any) -> None:
    """Same seed + same data → identical val scores across two runs."""
    train_bundle = toy_bundle(full_graph, "train")
    val_bundle = toy_bundle(full_graph, "validation")
    config = GnnTrainConfig(seed=5, lr=0.01, weight_decay=0.0, epochs=3, patience=2)
    stores = sorted((str(s), str(r), str(t)) for (s, r, t), _ in train_bundle.data.edge_items())
    in_dims = {nt: int(t.shape[1]) for nt, t in train_bundle.x.items()}

    runs = []
    for _ in range(2):
        torch.manual_seed(5)  # weight init must happen under the same seed
        model = HeteroSAGEClassifier(in_dims=in_dims, stores=stores, hidden_dim=16, num_layers=2, dropout=0.1)
        result = train_gnn(model, train_bundle, val_bundle, config, "cpu")
        model.eval()
        with torch.no_grad():
            runs.append(score_bundle(model, val_bundle))
        assert result.best_val_pr_auc >= 0.0
    assert np.allclose(runs[0], runs[1], atol=1e-6)


def test_train_gnn_requires_labels(full_graph: Any) -> None:
    """Bundles without labels raise instead of training on nothing."""
    bundle = toy_bundle(full_graph, "train")
    bundle.y = None
    config = GnnTrainConfig(seed=5, lr=0.01, weight_decay=0.0, epochs=1, patience=1)
    stores = sorted((str(s), str(r), str(t)) for (s, r, t), _ in bundle.data.edge_items())
    model = HeteroSAGEClassifier(
        in_dims={nt: int(t.shape[1]) for nt, t in bundle.x.items()},
        stores=stores,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
    )
    with pytest.raises(ValueError, match="requires labels"):
        train_gnn(model, bundle, bundle, config, "cpu")
