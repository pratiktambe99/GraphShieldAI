"""Whole-split evaluation: metrics bundle for one model on one split.

``evaluate_scores`` is the single place where the brief's required metric
set (§9.4) is assembled: ranking metrics, threshold metrics at a frozen
threshold, Precision@K / Recall@K for a defined review capacity, confusion
counts, prevalence and per-scenario recall. Accuracy is computed but is
never the headline (callers render it last, if at all).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from graphshield.evaluation.metrics import (
    FloatArray,
    IntArray,
    binary_metrics,
    pr_auc,
    precision_at_k,
    recall_at_k,
    roc_auc,
)


def evaluate_scores(
    y_true: IntArray,
    y_score: FloatArray,
    threshold: float,
    k_review: int,
    scenarios: NDArray[np.object_] | None = None,
    inference_latency_ms: float | None = None,
) -> dict[str, Any]:
    """Assemble the full evaluation bundle for one split.

    Args:
        y_true: integer labels (0/1).
        y_score: model fraud scores in ``[0, 1]``.
        threshold: frozen decision threshold (selected on validation only).
        k_review: analyst review capacity — size of the alert queue.
        scenarios: optional per-row scenario strings for breakdowns.
        inference_latency_ms: optional measured latency for this split.

    Returns:
        JSON-serialisable dict with sample counts, prevalence, ranking and
        threshold metrics, top-K metrics, confusion counts, and a
        per-scenario recall list.
    """
    n_samples = int(y_true.size)
    n_positives = int(np.count_nonzero(y_true == 1))
    bundle: dict[str, Any] = {
        "n_samples": n_samples,
        "n_positives": n_positives,
        "prevalence": n_positives / n_samples if n_samples else 0.0,
        "pr_auc": pr_auc(y_true, y_score),
        "roc_auc": roc_auc(y_true, y_score),
        "threshold": threshold,
        **binary_metrics(y_true, y_score, threshold),
        "precision_at_k": precision_at_k(y_true, y_score, k_review),
        "recall_at_k": recall_at_k(y_true, y_score, k_review),
        "k_review": k_review,
    }
    predicted = y_score >= threshold
    positives = y_true == 1
    bundle["accuracy"] = float(np.count_nonzero(predicted == positives) / n_samples if n_samples else 0.0)
    if inference_latency_ms is not None:
        bundle["inference_latency_ms"] = inference_latency_ms
    if scenarios is not None:
        bundle["by_scenario"] = _scenario_recall(y_true, predicted, scenarios)
    return bundle


def _scenario_recall(
    y_true: IntArray, predicted: NDArray[np.bool_], scenarios: NDArray[np.object_]
) -> list[dict[str, Any]]:
    """Recall at the frozen threshold for each fraud scenario present."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for pos, scenario in zip(np.flatnonzero(y_true == 1), scenarios[y_true == 1], strict=True):
        grouped[str(scenario) or "unknown"].append(int(pos))
    rows: list[dict[str, Any]] = []
    for scenario in sorted(grouped):
        positions = np.asarray(grouped[scenario], dtype=np.int64)
        caught = int(np.count_nonzero(predicted[positions]))
        rows.append(
            {
                "scenario": scenario,
                "n_fraud": int(positions.size),
                "caught_at_threshold": caught,
                "recall": caught / positions.size if positions.size else 0.0,
            }
        )
    return rows
