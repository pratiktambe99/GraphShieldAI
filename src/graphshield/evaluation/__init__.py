"""Evaluation utilities: labels, metrics, split bundles, report rendering.

Labels enter this package only at evaluation time and never flow into
feature matrices or model inputs (brief §226/§263).
"""

from graphshield.evaluation.evaluate import evaluate_scores
from graphshield.evaluation.labels import (
    LABEL_COLUMN,
    attach_labels,
    label_array,
    load_ground_truth,
    scenario_array,
)
from graphshield.evaluation.metrics import (
    ConfusionCounts,
    binary_metrics,
    confusion_at,
    pr_auc,
    precision_at_k,
    recall_at_k,
    roc_auc,
    select_threshold,
    to_int_labels,
)
from graphshield.evaluation.report import render_baseline_report

__all__ = [
    "LABEL_COLUMN",
    "ConfusionCounts",
    "attach_labels",
    "binary_metrics",
    "confusion_at",
    "evaluate_scores",
    "label_array",
    "load_ground_truth",
    "pr_auc",
    "precision_at_k",
    "recall_at_k",
    "render_baseline_report",
    "roc_auc",
    "scenario_array",
    "select_threshold",
    "to_int_labels",
]
