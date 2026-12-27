"""Phase 8 contract tests: the serving path must match the training path.

The service under test scores through the *same* components used in
training and evaluation (snapshot builder, Phase 4 matrices, train-fitted
standardiser, Phase 6 bundle/scoring code). These tests pin that contract:

1. a transaction scored via ``ScoringService`` equals its batch score;
2. the serving standardiser equals a fresh train-split fit;
3. unknown transaction ids are handled cleanly everywhere;
4. evidence / neighbourhood dispatch reaches the Phase 7 layer;
5. summary and metadata report truthful counts.

The model here is deliberately *untrained* (random weights) — contract, not
quality, is what these tests verify.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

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
from graphshield.inference import ScoredTransaction, ScoringService
from graphshield.investigation import RISK_CATEGORIES, risk_category
from graphshield.models.gnn import (
    GnnModel,
    build_bundle,
    build_model,
    fit_standardiser,
    score_bundle,
    snapshot_cutoffs,
)

_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
_MODEL_NAME = "gnn_sage"
_THRESHOLD = 0.5

# Lenient thresholds so rules can fire on the small dataset (same values the
# Phase 7 tests use); the real production values live in configs/.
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
    path = tmp_path_factory.mktemp("inference_dataset")
    generate_dataset(_SMALL_CONFIG, path)
    return path


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory, dataset: Path) -> Path:
    """Feature matrices, a frozen-threshold file and an untrained model.

    Built exactly the way the Phase 4/6 scripts build them, so the service
    consumes real on-disk artifacts rather than in-memory shortcuts.
    """
    root = tmp_path_factory.mktemp("inference_artifacts")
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
def service(dataset: Path, artifacts: Path) -> ScoringService:
    """The serving service under test (CPU, small dataset)."""
    return ScoringService(dataset, artifacts, _SERVICE_CONFIG, _SMALL_CONFIG, device="cpu")


@pytest.fixture(scope="module")
def batch_scores(dataset: Path, artifacts: Path) -> dict[str, dict[str, float]]:
    """Batch scores recomputed independently through the training path."""
    cutoffs = snapshot_cutoffs(_SMALL_CONFIG)
    train_frame = load_matrix(artifacts / "features", "train")
    standardiser = fit_standardiser(train_frame, FEATURE_COLUMNS)
    model = GnnModel.load(artifacts / "models" / _MODEL_NAME)
    model.eval()
    scores: dict[str, dict[str, float]] = {}
    for split_name in _SPLIT_NAMES:
        graph = build_graph(dataset, as_of=cutoffs[split_name] or None)
        frame = load_matrix(artifacts / "features", split_name)
        bundle = build_bundle(split_name, graph, frame, FEATURE_COLUMNS, standardiser, data=graph.data)
        with torch.no_grad():
            split_scores = score_bundle(model, bundle)
        scores[split_name] = {
            str(tx_id): float(score)
            for tx_id, score in zip(bundle.transaction_ids, split_scores, strict=True)
        }
    return scores


def _sample(ids: list[str], limit: int = 25) -> list[str]:
    """Deterministic even-spaced sample of transaction ids."""
    if len(ids) <= limit:
        return ids
    step = len(ids) / limit
    return [ids[round(index * step)] for index in range(limit)]


# -- contract 1: serving scores equal batch scores ----------------------------


def test_serving_scores_match_batch_scores(
    service: ScoringService, batch_scores: dict[str, dict[str, float]]
) -> None:
    """Serving scores equal the batch scores from the training path."""
    for split_name, scores in batch_scores.items():
        for tx_id in _sample(list(scores.keys())):
            scored = service.score_transaction(tx_id)
            assert scored is not None
            assert scored.split == split_name
            assert scored.fraud_score == pytest.approx(scores[tx_id], abs=1e-9)
            assert scored.requires_investigation == (scores[tx_id] >= _THRESHOLD)
            assert scored.risk_category == risk_category(scores[tx_id], _THRESHOLD, 0.5)


# -- contract 2: the serving standardiser is the train-split fit --------------


def test_standardiser_matches_train_fit(service: ScoringService, artifacts: Path) -> None:
    """The serving standardiser is exactly the train-split fit."""
    train_frame = load_matrix(artifacts / "features", "train")
    mean, std = fit_standardiser(train_frame, FEATURE_COLUMNS)
    served_mean, served_std = service.standardiser
    assert np.allclose(served_mean, mean)
    assert np.allclose(served_std, std)


# -- contract 3: unknown ids are handled cleanly ------------------------------


def test_unknown_transaction_handled_cleanly(service: ScoringService) -> None:
    """Unknown ids return None / empty results instead of raising."""
    assert service.score_transaction("TXN_DOES_NOT_EXIST") is None
    assert service.split_of("TXN_DOES_NOT_EXIST") is None
    assert service.transaction_info("TXN_DOES_NOT_EXIST") is None
    assert service.evidence_for("TXN_DOES_NOT_EXIST") == []
    assert service.neighbourhood_for("TXN_DOES_NOT_EXIST") == []


# -- contract 4: result record, evidence and neighbourhood dispatch -----------


def test_scored_transaction_json_shape(service: ScoringService) -> None:
    """The JSON record matches the brief's response contract."""
    scored = service.score_transaction(next(iter(batch_split_ids(service))))
    assert isinstance(scored, ScoredTransaction)
    payload = scored.to_json()
    assert set(payload) == {
        "transaction_id",
        "fraud_score",
        "risk_category",
        "split",
        "threshold",
        "model_name",
        "model_version",
        "requires_investigation",
    }
    assert payload["model_name"] == _MODEL_NAME
    assert payload["model_version"] == __version__
    assert payload["threshold"] == _THRESHOLD
    assert payload["risk_category"] in RISK_CATEGORIES


def batch_split_ids(service: ScoringService) -> list[str]:
    """One transaction id per split, for record-shape checks."""
    ids: list[str] = []
    seen: set[str] = set()
    for tx_id in service._scores:  # noqa: SLF001 - test probes internals on purpose
        split = service.split_of(tx_id)
        assert split is not None
        if split not in seen:
            seen.add(split)
            ids.append(tx_id)
    return ids


def test_evidence_and_neighbourhood_dispatch(service: ScoringService) -> None:
    """Evidence and neighbourhood requests dispatch to the Phase 7 layer."""
    found_evidence = False
    for checked, tx_id in enumerate(
        service._scores  # noqa: SLF001 - test probes internals on purpose
    ):
        neighbours = service.neighbourhood_for(tx_id)
        assert len(neighbours) <= 200
        for record in neighbours:
            assert record.hop >= 1
            assert record.node_type and record.node_id and record.relation
        evidence = service.evidence_for(tx_id)
        for item in evidence:
            assert item.description
            assert item.facts
        if evidence:
            found_evidence = True
        if found_evidence and checked > 50:
            break
    assert found_evidence, "no evidence fired on the small dataset"


# -- contract 5: truthful summaries -------------------------------------------


def test_score_summary_counts(service: ScoringService, batch_scores: dict[str, dict[str, float]]) -> None:
    """Summary counts agree with independently recomputed batch scores."""
    summary = service.score_summary()
    assert summary["total_transactions"] == sum(len(s) for s in batch_scores.values())
    for split_name, split_summary in summary["splits"].items():
        scores = batch_scores[split_name]
        assert split_summary["transactions"] == len(scores)
        assert split_summary["alerts"] == sum(1 for s in scores.values() if s >= _THRESHOLD)
        assert split_summary["high"] + split_summary["medium"] + split_summary["low"] == len(scores)


def test_model_metadata(service: ScoringService) -> None:
    """Metadata reports model identity, threshold and snapshot provenance."""
    metadata = service.model_metadata()
    assert metadata["model_name"] == _MODEL_NAME
    assert metadata["model_version"] == __version__
    assert metadata["threshold"] == _THRESHOLD
    assert metadata["feature_count"] == len(FEATURE_COLUMNS)
    assert set(metadata["splits"]) == set(_SPLIT_NAMES)


# -- the classmethod entry point and config validation ------------------------


def test_load_classmethod_matches_direct_construction(
    dataset: Path, artifacts: Path, tmp_path: Path, service: ScoringService
) -> None:
    """``ScoringService.load`` from config files matches direct construction."""
    config_path = tmp_path / "investigation.json"
    generation_path = tmp_path / "generation.json"
    config_path.write_text(json.dumps(_SERVICE_CONFIG), encoding="utf-8")
    generation_path.write_text(json.dumps(_SMALL_CONFIG), encoding="utf-8")
    loaded = ScoringService.load(
        dataset,
        artifacts,
        config_path=config_path,
        generation_config_path=generation_path,
        device="cpu",
    )
    assert loaded.score_summary() == service.score_summary()


def test_missing_config_section_rejected(dataset: Path, artifacts: Path) -> None:
    """A config missing a required section is rejected up front."""
    broken = {key: value for key, value in _SERVICE_CONFIG.items() if key != "evidence"}
    with pytest.raises(ValueError, match="evidence"):
        ScoringService(dataset, artifacts, broken, _SMALL_CONFIG, device="cpu")
