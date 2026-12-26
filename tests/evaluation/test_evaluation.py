"""Tests for label joining, split evaluation bundles and report rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from graphshield.evaluation import (
    attach_labels,
    evaluate_scores,
    label_array,
    load_ground_truth,
    render_baseline_report,
    scenario_array,
)


def _write_dataset(tmp_path: Path) -> Path:
    """Create a minimal dataset directory with a labels file."""
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    pd.DataFrame(
        {
            "transaction_id": ["T1", "T3"],
            "fraud_scenario": ["burst", "shared_device"],
            "scenario_group_id": ["G1", "G2"],
        }
    ).to_csv(labels_dir / "fraud_scenario_ground_truth.csv", index=False)
    return tmp_path


def test_load_ground_truth_validates(tmp_path: Path) -> None:
    """Missing files and duplicate ids are rejected."""
    dataset = _write_dataset(tmp_path)
    frame = load_ground_truth(dataset)
    assert len(frame) == 2

    with pytest.raises(FileNotFoundError):
        load_ground_truth(tmp_path / "nowhere")

    bad = tmp_path / "bad"
    (bad / "labels").mkdir(parents=True)
    pd.DataFrame(
        {"transaction_id": ["T1", "T1"], "fraud_scenario": ["a", "b"], "scenario_group_id": ["1", "2"]}
    ).to_csv(bad / "labels" / "fraud_scenario_ground_truth.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_ground_truth(bad)


def test_attach_labels_marks_only_listed_ids() -> None:
    """Only transactions in the ground truth become fraud."""
    matrix = pd.DataFrame({"transaction_id": ["T1", "T2", "T3", "T4"]})
    ground_truth = pd.DataFrame(
        {
            "transaction_id": ["T1", "T3"],
            "fraud_scenario": ["burst", "shared_device"],
            "scenario_group_id": ["G1", "G2"],
        }
    )
    out = attach_labels(matrix, ground_truth)
    assert out["is_fraud"].tolist() == [1, 0, 1, 0]
    assert scenario_array(out).tolist() == ["burst", "", "shared_device", ""]


def test_label_array_requires_attached_labels() -> None:
    """Forgetting attach_labels fails loudly instead of silently mislabeling."""
    frame = pd.DataFrame({"transaction_id": ["T1"]})
    with pytest.raises(ValueError, match="attach_labels"):
        label_array(frame)


def test_evaluate_scores_bundle_completeness() -> None:
    """The bundle carries every metric the brief requires (§9.4)."""
    y = np.array([1, 0, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.9, 0.8, 0.6, 0.2, 0.1], dtype=np.float64)
    scenarios = np.array(["burst", "", "velocity", "", ""], dtype=object)
    bundle = evaluate_scores(y, scores, 0.5, k_review=3, scenarios=scenarios)
    for key in (
        "n_samples",
        "n_positives",
        "prevalence",
        "pr_auc",
        "roc_auc",
        "threshold",
        "precision",
        "recall",
        "f1",
        "fpr",
        "precision_at_k",
        "recall_at_k",
        "accuracy",
        "by_scenario",
    ):
        assert key in bundle, key
    assert bundle["n_positives"] == 2
    assert bundle["prevalence"] == pytest.approx(0.4)
    by_scenario = {row["scenario"]: row for row in bundle["by_scenario"]}
    assert by_scenario["burst"]["caught_at_threshold"] == 1
    assert by_scenario["velocity"]["caught_at_threshold"] == 1


def test_render_report_includes_reproducibility_and_tables() -> None:
    """The rendered report names the commit and both split tables."""
    y = np.array([1, 0], dtype=np.int64)
    scores = np.array([0.9, 0.1], dtype=np.float64)
    from graphshield.evaluation import evaluate_scores as evaluate

    results = {"xgboost": {"validation": evaluate(y, scores, 0.5, 1), "test": evaluate(y, scores, 0.5, 1)}}
    report = render_baseline_report(
        results, git_commit="abc123", dataset_dir="data/generated", config_path="configs/baselines.json"
    )
    assert "abc123" in report
    assert "## Split: validation" in report
    assert "## Split: test" in report
    assert "PR-AUC" in report
