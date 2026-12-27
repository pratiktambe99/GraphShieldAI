"""Fixtures for the API tests: small dataset, real artifacts, live app.

The app under test is started through ``create_app`` + ``TestClient`` so
the lifespan (service loading) runs exactly as it does in production.
Dataset and artifacts are built the same way the Phase 4/6 scripts build
them; the model is deliberately untrained — these tests verify the HTTP
contract, not model quality.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from app.backend import create_app
from app.backend.config import BackendSettings
from fastapi.testclient import TestClient

from graphshield import __version__
from graphshield.data.generator import generate_dataset
from graphshield.features import (
    FEATURE_COLUMNS,
    build_raw_feature_frame,
    fit_and_encode,
    load_matrix,
    load_splits,
    save_feature_artifacts,
)
from graphshield.graph.builder import build_graph
from graphshield.inference import ScoringService
from graphshield.models.gnn import (
    build_bundle,
    build_model,
    fit_standardiser,
    snapshot_cutoffs,
)

_MODEL_NAME = "gnn_sage"
_THRESHOLD = 0.5

# Lenient evidence thresholds so rules can fire on the small dataset (same
# values the Phase 7 / inference tests use).
_LENIENT_EVIDENCE: dict[str, dict[str, Any]] = {
    "shared_device": {"min_accounts": 2, "severity": 0.9},
    "velocity": {"window_hours": 72, "min_transactions": 3, "severity": 0.7},
    "amount_spike": {"min_multiplier": 2.0, "min_history_transactions": 2, "severity": 0.6},
    "new_device": {"first_seen_days": 3, "severity": 0.5},
    "layering_chain": {"window_hours": 96, "min_hops": 1, "severity": 0.8},
    "cross_border_high_value": {"min_amount": 0.0, "severity": 0.4},
}

_SMALL_CONFIG: dict[str, Any] = {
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

_SERVICE_CONFIG: dict[str, Any] = {
    "seed": 11,
    "model_name": _MODEL_NAME,
    "risk_bands": {"medium_fraction": 0.5},
    "neighbourhood": {"max_hops": 2, "max_nodes": 200, "max_per_type": 25},
    "evidence": _LENIENT_EVIDENCE,
}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small generated dataset shared across these tests."""
    path = tmp_path_factory.mktemp("api_dataset")
    generate_dataset(_SMALL_CONFIG, path)
    return path


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory, dataset: Path) -> Path:
    """Feature matrices, frozen threshold and an untrained saved model."""
    root = tmp_path_factory.mktemp("api_artifacts")
    frame = build_raw_feature_frame(dataset)
    splits = load_splits(dataset)
    matrices, encoder = fit_and_encode(frame, splits)
    save_feature_artifacts(root, matrices, encoder)

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "gnn_metrics.json").write_text(
        json.dumps({"thresholds": {_MODEL_NAME: _THRESHOLD}}), encoding="utf-8"
    )

    cutoffs = snapshot_cutoffs(_SMALL_CONFIG)
    train_frame = load_matrix(root / "features", "train")
    standardiser = fit_standardiser(train_frame, FEATURE_COLUMNS)
    train_graph = build_graph(dataset, as_of=cutoffs["train"])
    bundle = build_bundle(
        "train", train_graph, train_frame, FEATURE_COLUMNS, standardiser, data=train_graph.data
    )
    torch.manual_seed(0)
    model = build_model(
        "HeteroSAGEClassifier",
        in_dims={ntype: int(tensor.shape[1]) for ntype, tensor in bundle.x.items()},
        stores=sorted((str(src), str(rel), str(dst)) for (src, rel, dst), _ in bundle.data.edge_items()),
        hidden_dim=32,
        num_layers=2,
        dropout=0.1,
    )
    model.save(models_dir / _MODEL_NAME)
    return root


@pytest.fixture(scope="module")
def config_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Investigation and generation config files for ``ScoringService.load``."""
    root = tmp_path_factory.mktemp("api_configs")
    investigation = root / "investigation.json"
    generation = root / "generation.json"
    investigation.write_text(json.dumps(_SERVICE_CONFIG), encoding="utf-8")
    generation.write_text(json.dumps(_SMALL_CONFIG), encoding="utf-8")
    return investigation, generation


def _synthetic_alert(
    alert_id: str, transaction_id: str, score: float, category: str, created_at: str
) -> dict[str, Any]:
    """One test-fixture alert (synthetic ids; the feed is file-backed)."""
    return {
        "alert_id": alert_id,
        "transaction_id": transaction_id,
        "fraud_score": score,
        "risk_category": category,
        "threshold": _THRESHOLD,
        "model_name": _MODEL_NAME,
        "model_version": __version__,
        "requires_investigation": True,
        "review_status": "NEW",
        "created_at": created_at,
        "evidence": [],
        # Mirrors the Phase 7 on-disk schema (no BFS parent fields) so the
        # alerts endpoint stays compatible with older alert files.
        "neighbours": [
            {
                "node_type": "account",
                "node_id": "ACC_0000001",
                "hop": 1,
                "relation": "sends_to",
                "observed_at": None,
            }
        ],
    }


@pytest.fixture(scope="module")
def alerts_file(artifacts: Path, dataset: Path) -> Path:
    """A small alerts.json so the alert endpoints have real queue content."""
    transactions = pd.read_csv(dataset / "raw" / "transactions.csv")
    first, second = transactions["transaction_id"].iloc[0], transactions["transaction_id"].iloc[1]
    payload = {
        "model_name": _MODEL_NAME,
        "split": "test",
        "threshold": _THRESHOLD,
        "alerts": [
            _synthetic_alert(f"ALR_{first}", str(first), 0.97, "HIGH", "2025-01-09T12:00:00+00:00"),
            _synthetic_alert(f"ALR_{second}", str(second), 0.61, "MEDIUM", "2025-01-08T06:30:00+00:00"),
        ],
    }
    alerts_dir = artifacts / "alerts"
    alerts_dir.mkdir(parents=True, exist_ok=True)
    path = alerts_dir / "alerts.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def client(
    dataset: Path, artifacts: Path, config_files: tuple[Path, Path], alerts_file: Path
) -> Iterator[TestClient]:
    """A running API client (lifespan builds the scoring service once)."""
    investigation, generation = config_files
    settings = BackendSettings(
        dataset_dir=dataset,
        artifacts_dir=artifacts,
        investigation_config=investigation,
        generation_config=generation,
        log_level="WARNING",
        device="cpu",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def service(client: TestClient) -> ScoringService:
    """The scoring service the running app loaded (for cross-checks)."""
    state = getattr(client.app, "state", None)  # TestClient.app is loosely typed
    assert state is not None
    loaded = state.scoring_service
    assert isinstance(loaded, ScoringService)
    return loaded


@pytest.fixture(scope="module")
def sample_ids(service: ScoringService) -> list[str]:
    """Two real transaction ids from different splits, for endpoint checks."""
    ids: list[str] = []
    seen: set[str] = set()
    for tx_id in service._scores:  # noqa: SLF001 - test probes internals on purpose
        split = service.split_of(tx_id)
        assert split is not None
        if split not in seen:
            seen.add(split)
            ids.append(tx_id)
        if len(ids) == 2:
            break
    assert len(ids) == 2
    return ids
