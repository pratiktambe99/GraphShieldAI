"""Run the Phase 5 baseline experiment end to end.

Flow (leakage discipline enforced by construction):

1. Load the persisted per-split feature matrices and the fraud labels.
2. Fit all three baselines on the **training split only** (validation is
   passed solely for early stopping / monitoring, never for metrics).
3. Select operating thresholds on **validation** (max-F1) and freeze them.
4. Evaluate the **test split exactly once** with the frozen thresholds.
5. Persist models + metrics bundles to ``artifacts/models/`` and render
   ``docs/reports/baselines.md``.

Example:
    python scripts/run_baselines.py --dataset data/generated
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from graphshield.evaluation import (
    attach_labels,
    evaluate_scores,
    label_array,
    load_ground_truth,
    render_baseline_report,
    scenario_array,
    select_threshold,
)
from graphshield.features import FEATURE_COLUMNS, load_matrix
from graphshield.models.baselines import (
    BaselineModel,
    MlpBaseline,
    RuleBaseline,
    XgbBaseline,
    feature_matrix,
    load_baseline_config,
)


def _git_commit() -> str:
    """Current git commit, or ``unknown`` outside a repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _package_versions() -> dict[str, str]:
    """Record versions that influence reproducibility."""
    import numpy
    import pandas
    import torch
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "torch": torch.__version__,
        "xgboost": xgboost.__version__,
        "platform": platform.platform(),
    }


def _file_sha256(path: Path) -> str:
    """Hash a file's contents for the reproducibility manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_models(config: dict[str, Any]) -> dict[str, BaselineModel]:
    """Instantiate the three baselines from config sections."""
    seed = int(config["seed"])
    rules = config["rules"]
    return {
        "rules": RuleBaseline(
            velocity_cap=int(rules["velocity_cap"]),
            shared_device_cap=int(rules["shared_device_cap"]),
        ),
        "xgboost": XgbBaseline(params=dict(config["xgboost"]), seed=seed),
        "mlp": MlpBaseline(params=dict(config["mlp"]), seed=seed),
    }


def main(argv: list[str] | None = None) -> int:
    """Train, freeze thresholds, evaluate once, persist artifacts and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/generated"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/reports/baselines.md"))
    args = parser.parse_args(argv)

    config = load_baseline_config(args.config)
    seed = int(config["seed"])
    np.random.seed(seed)
    k_review = int(config["k_review"])

    print(f"Loading feature matrices from {args.artifacts / 'features'}")
    splits = {
        name: load_matrix(args.artifacts / "features", name) for name in ("train", "validation", "test")
    }
    ground_truth = load_ground_truth(args.dataset)
    eval_frames = {name: attach_labels(frame, ground_truth) for name, frame in splits.items()}

    x_train = feature_matrix(eval_frames["train"], FEATURE_COLUMNS)
    y_train = label_array(eval_frames["train"])
    x_val = feature_matrix(eval_frames["validation"], FEATURE_COLUMNS)
    y_val = label_array(eval_frames["validation"])

    print(f"Train: {len(y_train)} rows, {int(y_train.sum())} fraud | Val: {len(y_val)} rows")
    models = _build_models(config)
    results: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in models}
    thresholds: dict[str, float] = {}

    for name, model in models.items():
        print(f"Fitting {name} ...")
        model.fit(x_train, y_train, x_val=x_val, y_val=y_val)

        # Validation evaluation + threshold freezing (test untouched here).
        started = time.perf_counter()
        val_scores = model.predict_proba(x_val)
        val_latency = (time.perf_counter() - started) * 1000.0
        if name == "rules":
            # The rule baseline is not tuned: fixed 0.5 decision boundary.
            threshold = 0.5
        else:
            threshold, _ = select_threshold(y_val, val_scores)
        thresholds[name] = threshold
        results[name]["validation"] = evaluate_scores(
            y_val, val_scores, threshold, k_review, inference_latency_ms=val_latency
        )
        print(f"  {name}: val PR-AUC={results[name]['validation']['pr_auc']:.4f} threshold={threshold:.4f}")

        model.save(args.artifacts / "models" / name)

    # Test split: evaluated exactly once, with frozen thresholds.
    x_test = feature_matrix(eval_frames["test"], FEATURE_COLUMNS)
    y_test = label_array(eval_frames["test"])
    scenarios_test = scenario_array(eval_frames["test"])
    print(f"Test: {len(y_test)} rows, {int(y_test.sum())} fraud — final evaluation")
    for name, model in models.items():
        started = time.perf_counter()
        test_scores = model.predict_proba(x_test)
        latency = (time.perf_counter() - started) * 1000.0
        results[name]["test"] = evaluate_scores(
            y_test,
            test_scores,
            thresholds[name],
            k_review,
            scenarios=scenarios_test,
            inference_latency_ms=latency,
        )
        print(
            f"  {name}: test PR-AUC={results[name]['test']['pr_auc']:.4f} "
            f"precision@{k_review}={results[name]['test']['precision_at_k']:.4f} "
            f"recall@{k_review}={results[name]['test']['recall_at_k']:.4f}"
        )

    # Persist everything.
    models_root = args.artifacts / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    metrics_path = models_root / "baseline_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "results": results,
                "thresholds": thresholds,
                "k_review": k_review,
                "feature_columns": list(FEATURE_COLUMNS),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    manifest = {
        "git_commit": _git_commit(),
        "config_path": str(args.config),
        "config_sha256": _file_sha256(args.config),
        "feature_manifest_sha256": _file_sha256(args.artifacts / "features" / "manifest.json"),
        "packages": _package_versions(),
        "seed": seed,
    }
    (models_root / "baseline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_baseline_report(
            results,
            git_commit=manifest["git_commit"],
            dataset_dir=str(args.dataset),
            config_path=str(args.config),
        ),
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Manifest: {models_root / 'baseline_manifest.json'}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
