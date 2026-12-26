"""Run the Phase 6 GNN experiment end to end.

Flow (leakage discipline identical to Phase 5, plus snapshot point-in-time
guarantees from Phase 3):

1. Build three point-in-time graph snapshots (train / validation / test)
   from the generation config's split boundaries.
2. Load the persisted per-split feature matrices and fraud labels; assemble
   leakage-safe bundles (labels are targets, never node features).
3. Train the heterogeneous GraphSAGE and the R-GCN on the **training
   snapshot only**, early-stopping on validation PR-AUC.
4. Train the ablation (GraphSAGE without USES_DEVICE edges) under the same
   protocol — the hypothesis test for "structure matters".
5. Freeze operating thresholds on **validation** (max-F1), then evaluate the
   **test split exactly once** per model with the frozen threshold.
6. Persist models + metrics + manifest to ``artifacts/models/`` and render
   ``docs/reports/gnns.md``.

Example:
    python scripts/run_gnns.py --dataset data/generated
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
import torch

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
from graphshield.models.gnn import (
    GnnBundle,
    GnnModel,
    GnnTrainConfig,
    GnnTrainResult,
    build_bundle,
    build_model,
    build_snapshots,
    fit_standardiser,
    remove_device_stores,
    score_bundle,
    snapshot_cutoffs,
    train_gnn,
)

Store = tuple[str, str, str]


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
    import torch_geometric

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "platform": platform.platform(),
    }


def _file_sha256(path: Path) -> str:
    """Hash a file's contents for the reproducibility manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_device(requested: str) -> str:
    """Map ``auto`` to cuda when available."""
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _all_stores(bundle: GnnBundle) -> list[Store]:
    """Every edge store of the bundle graph, sorted and stringified."""
    stores = [(str(s), str(r), str(t)) for (s, r, t), _ in bundle.data.edge_items()]
    return sorted(stores)


def _in_dims(bundle: GnnBundle) -> dict[str, int]:
    """Feature width per node type for the bundle."""
    return {ntype: int(tensor.shape[1]) for ntype, tensor in bundle.x.items()}


def _score_with_latency(model: GnnModel, bundle: GnnBundle) -> tuple[np.ndarray, float]:
    """Score a bundle, measuring wall-clock inference latency in ms."""
    model.eval()
    started = time.perf_counter()
    with torch.no_grad():
        scores = score_bundle(model, bundle)
    return scores, (time.perf_counter() - started) * 1000.0


def _error_analysis_rows(
    results: dict[str, dict[str, dict[str, Any]]],
    y_test: np.ndarray,
    test_scores: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> list[str]:
    """Markdown rows comparing missed vs caught fraud scores per model."""
    lines = [
        "| Model | Missed fraud | Mean score (missed) | Mean score (caught) |",
        "|---|---|---|---|",
    ]
    for model_name in results:
        scores = test_scores.get(model_name)
        if scores is None:
            continue
        fraud = y_test == 1
        caught = fraud & (scores >= thresholds[model_name])
        missed = fraud & ~caught
        missed_mean = float(scores[missed].mean()) if np.any(missed) else float("nan")
        caught_mean = float(scores[caught].mean()) if np.any(caught) else float("nan")
        lines.append(
            f"| {model_name} | {int(np.count_nonzero(missed))} | {missed_mean:.4f} | {caught_mean:.4f} |"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Train both GNNs + ablation, freeze thresholds, evaluate once, persist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/generated"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/gnns.json"))
    parser.add_argument("--generation-config", type=Path, default=Path("configs/dev.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/reports/gnns.md"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    with args.config.open(encoding="utf-8") as handle:
        config: dict[str, Any] = json.load(handle)
    for section in ("seed", "k_review", "gnn"):
        if section not in config:
            msg = f"gnn config missing section: {section}"
            raise ValueError(msg)
    with args.generation_config.open(encoding="utf-8") as handle:
        generation_config: dict[str, Any] = json.load(handle)

    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)  # before any model construction (weight init)
    k_review = int(config["k_review"])
    gnn_params = config["gnn"]
    train_config = GnnTrainConfig(
        seed=seed,
        lr=float(gnn_params["lr"]),
        weight_decay=float(gnn_params["weight_decay"]),
        epochs=int(gnn_params["epochs"]),
        patience=int(gnn_params["patience"]),
    )
    device = _resolve_device(args.device)
    print(f"Device: {device}")

    print(f"Loading feature matrices from {args.artifacts / 'features'}")
    splits = {
        name: load_matrix(args.artifacts / "features", name) for name in ("train", "validation", "test")
    }
    ground_truth = load_ground_truth(args.dataset)
    eval_frames = {name: attach_labels(frame, ground_truth) for name, frame in splits.items()}

    cutoffs = snapshot_cutoffs(generation_config)
    print(f"Snapshot cutoffs: {cutoffs}")
    print("Building point-in-time snapshots (deterministic, Phase 3 builder) ...")
    graphs = build_snapshots(args.dataset, cutoffs)

    standardiser = fit_standardiser(eval_frames["train"], FEATURE_COLUMNS)

    def make_bundles(use_device_edges: bool) -> dict[str, GnnBundle]:
        """Bundles for all three splits, optionally with device edges removed."""
        bundles: dict[str, GnnBundle] = {}
        for split_name in ("train", "validation", "test"):
            graph = graphs[split_name]
            data = graph.data if use_device_edges else remove_device_stores(graph.data)
            frame = eval_frames[split_name]
            bundles[split_name] = build_bundle(
                split_name,
                graph,
                frame,
                FEATURE_COLUMNS,
                standardiser,
                y=label_array(frame),
                scenarios=scenario_array(frame),
                data=data,
            )
        return bundles

    bundles = make_bundles(use_device_edges=True)
    ablation_bundles = make_bundles(use_device_edges=False)

    architectures: dict[str, dict[str, Any]] = {
        "gnn_sage": {"class": "HeteroSAGEClassifier", "bundles": bundles},
        "gnn_rgcn": {"class": "RGCNClassifier", "bundles": bundles},
        "gnn_sage_no_device": {"class": "HeteroSAGEClassifier", "bundles": ablation_bundles},
    }

    results: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in architectures}
    thresholds: dict[str, float] = {}
    train_results: dict[str, dict[str, Any]] = {}
    test_scores: dict[str, np.ndarray] = {}

    for model_name, spec in architectures.items():
        model_bundles: dict[str, GnnBundle] = spec["bundles"]
        train_bundle = model_bundles["train"]
        val_bundle = model_bundles["validation"]
        model = build_model(
            str(spec["class"]),
            in_dims=_in_dims(train_bundle),
            stores=_all_stores(train_bundle),
            hidden_dim=int(gnn_params["hidden_dim"]),
            num_layers=int(gnn_params["num_layers"]),
            dropout=float(gnn_params["dropout"]),
        )
        print(f"Training {model_name} on {train_bundle.split_name} snapshot ...")
        result: GnnTrainResult = train_gnn(model, train_bundle, val_bundle, train_config, device)
        train_results[model_name] = {
            "best_val_pr_auc": result.best_val_pr_auc,
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "final_train_loss": result.final_train_loss,
        }
        print(
            f"  best val PR-AUC={result.best_val_pr_auc:.4f} @ epoch {result.best_epoch} "
            f"({result.epochs_run} epochs)"
        )

        val_device = val_bundle.to(device)
        val_scores, val_latency = _score_with_latency(model, val_device)
        threshold, _ = select_threshold(val_bundle.y, val_scores)
        thresholds[model_name] = threshold
        results[model_name]["validation"] = evaluate_scores(
            val_bundle.y, val_scores, threshold, k_review, inference_latency_ms=val_latency
        )
        print(f"  {model_name}: frozen threshold={threshold:.4f}")

        model.save(args.artifacts / "models" / model_name)

    # Test split: evaluated exactly once per model, with frozen thresholds.
    y_test = label_array(eval_frames["test"])
    scenarios_test = scenario_array(eval_frames["test"])
    print(f"Test: {len(y_test)} rows, {int(y_test.sum())} fraud — final evaluation")
    for model_name, spec in architectures.items():
        test_bundle = spec["bundles"]["test"].to(device)
        model = GnnModel.load(args.artifacts / "models" / model_name)
        model.to(device)
        scores, latency = _score_with_latency(model, test_bundle)
        test_scores[model_name] = scores
        results[model_name]["test"] = evaluate_scores(
            y_test,
            scores,
            thresholds[model_name],
            k_review,
            scenarios=scenarios_test,
            inference_latency_ms=latency,
        )
        bundle = results[model_name]["test"]
        print(
            f"  {model_name}: test PR-AUC={bundle['pr_auc']:.4f} "
            f"P@{k_review}={bundle['precision_at_k']:.4f} R@{k_review}={bundle['recall_at_k']:.4f}"
        )

    # Persist everything.
    models_root = args.artifacts / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    metrics_path = models_root / "gnn_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "results": results,
                "thresholds": thresholds,
                "train_results": train_results,
                "k_review": k_review,
                "feature_columns": list(FEATURE_COLUMNS),
                "snapshot_cutoffs": cutoffs,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    device_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu"
    manifest = {
        "git_commit": _git_commit(),
        "config_path": str(args.config),
        "config_sha256": _file_sha256(args.config),
        "generation_config_path": str(args.generation_config),
        "generation_config_sha256": _file_sha256(args.generation_config),
        "feature_manifest_sha256": _file_sha256(args.artifacts / "features" / "manifest.json"),
        "packages": _package_versions(),
        "seed": seed,
        "device": device_name,
        "snapshot_cutoffs": cutoffs,
        "snapshot_strategy": (
            "Each split scored on the graph snapshotted at its window end "
            "(train: start+train_end_day, validation: start+validation_end_day, "
            "test: full graph). Snapshots exclude anything observed after the "
            "cutoff; training never sees later windows."
        ),
    }
    (models_root / "gnn_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    extra_sections = "\n".join(
        [
            "## Snapshot strategy (documented safe-snapshot option)",
            "",
            f"- Train snapshot as_of `{cutoffs['train']}`; validation `{cutoffs['validation']}`; "
            "test on the full graph (test is the final window).",
            "- Snapshots exclude nodes/edges observed after the cutoff (Phase 3 invariants); "
            "training never sees validation or test transactions.",
            "- Within a split window, transactions may see edges up to the window end — "
            "consistent with the 24h label delay; no cross-window leakage.",
            "",
            "## Error analysis (test split, frozen thresholds)",
            "",
            *_error_analysis_rows(results, y_test, test_scores, thresholds),
            "",
            "Missed-fraud mean scores well below the frozen threshold indicate the model "
            "ranks those frauds low overall; near-threshold misses would indicate boundary "
            "calibration issues instead.",
        ]
    )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_baseline_report(
            results,
            git_commit=manifest["git_commit"],
            dataset_dir=str(args.dataset),
            config_path=str(args.config),
            title="GNN Experiment Report (Phase 6)",
            extra_sections=extra_sections,
        ),
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Manifest: {models_root / 'gnn_manifest.json'}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
