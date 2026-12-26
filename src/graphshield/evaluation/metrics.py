"""Binary-classification metrics for fraud evaluation.

Fraud detection runs under extreme class imbalance (about 1% prevalence in
this project), so ranking quality — not accuracy — is the headline. This
module implements the metric set required by the project brief:

* ``pr_auc`` — average precision summarising the precision-recall curve
  (primary metric, matching scikit-learn's ``average_precision_score``).
* ``roc_auc`` — ROC AUC via the tie-corrected Mann-Whitney U statistic.
* ``binary_metrics`` — precision / recall / F1 / FPR plus confusion counts
  at a fixed decision threshold.
* ``precision_at_k`` / ``recall_at_k`` — quality of the top-K alerts an
  analyst would actually review.
* ``select_threshold`` — picks the operating threshold on validation data
  only; the caller freezes it before touching the test split.

All functions take plain numpy arrays and never inspect the input frame's
other columns, which keeps label handling auditable in one place
(:mod:`graphshield.evaluation.labels`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ConfusionCounts:
    """Counts underlying every threshold-dependent metric."""

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @property
    def total(self) -> int:
        """Total number of evaluated transactions."""
        return self.true_positives + self.false_positives + self.false_negatives + self.true_negatives


def _validate(y_true: IntArray, y_score: FloatArray) -> None:
    """Raise when labels and scores cannot describe the same samples."""
    if y_true.shape != y_score.shape:
        msg = f"shape mismatch: y_true {y_true.shape} vs y_score {y_score.shape}"
        raise ValueError(msg)
    if y_true.size == 0:
        msg = "empty evaluation sample"
        raise ValueError(msg)


def to_int_labels(values: NDArray[np.bool_] | NDArray[np.int_]) -> IntArray:
    """Convert boolean/int label arrays to ``{0, 1}`` integers."""
    return np.asarray(values).astype(np.int64)


def confusion_at(y_true: IntArray, y_score: FloatArray, threshold: float) -> ConfusionCounts:
    """Confusion counts when ``y_score >= threshold`` predicts fraud."""
    _validate(y_true, y_score)
    predicted = y_score >= threshold
    positives = y_true == 1
    return ConfusionCounts(
        true_positives=int(np.count_nonzero(predicted & positives)),
        false_positives=int(np.count_nonzero(predicted & ~positives)),
        false_negatives=int(np.count_nonzero(~predicted & positives)),
        true_negatives=int(np.count_nonzero(~predicted & ~positives)),
    )


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Division that reports 0.0 for a zero denominator."""
    return numerator / denominator if denominator else 0.0


def binary_metrics(y_true: IntArray, y_score: FloatArray, threshold: float) -> dict[str, float | int]:
    """Precision, recall, F1 and FPR at ``threshold``, plus confusion counts.

    Undefined ratios (zero denominators) are reported as 0.0; the counts are
    included so callers can see *why* a ratio is undefined.
    """
    counts = confusion_at(y_true, y_score, threshold)
    precision = _safe_ratio(counts.true_positives, counts.true_positives + counts.false_positives)
    recall = _safe_ratio(counts.true_positives, counts.true_positives + counts.false_negatives)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
    fpr = _safe_ratio(counts.false_positives, counts.false_positives + counts.true_negatives)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "true_negatives": counts.true_negatives,
    }


def pr_auc(y_true: IntArray, y_score: FloatArray) -> float:
    """Average precision over the ranked prediction list.

    Equivalent to scikit-learn's ``average_precision_score``:
    ``sum(position precision * recall increment)``. Returns NaN when the
    split contains no positives (the metric is undefined).
    """
    _validate(y_true, y_score)
    total_positives = int(np.count_nonzero(y_true == 1))
    if total_positives == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="stable")
    labels = y_true[order]
    tp_cumulative = np.cumsum(labels)
    position_precision = tp_cumulative / np.arange(1, labels.size + 1)
    recall_increments = np.where(labels == 1, 1.0 / total_positives, 0.0)
    return float(np.sum(position_precision * recall_increments))


def roc_auc(y_true: IntArray, y_score: FloatArray) -> float:
    """ROC AUC via the tie-corrected Mann-Whitney U statistic."""
    _validate(y_true, y_score)
    n_positives = int(np.count_nonzero(y_true == 1))
    n_negatives = int(np.count_nonzero(y_true == 0))
    if n_positives == 0 or n_negatives == 0:
        return float("nan")

    order = np.argsort(y_score, kind="stable")
    sorted_scores = y_score[order]
    size = sorted_scores.size
    ranks = np.empty(size, dtype=np.float64)
    i = 0
    while i < size:
        j = i
        while j < size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = (i + 1 + j) / 2.0  # average rank across the tie group
        i = j
    rank_by_position = np.empty(size, dtype=np.float64)
    rank_by_position[order] = ranks
    rank_sum_positives = float(np.sum(rank_by_position[y_true == 1]))
    u = rank_sum_positives - n_positives * (n_positives + 1) / 2.0
    return u / (n_positives * n_negatives)


def precision_at_k(y_true: IntArray, y_score: FloatArray, k: int) -> float:
    """Fraction of fraud among the top-K highest-scoring transactions."""
    _validate(y_true, y_score)
    if k <= 0:
        return float("nan")
    k = min(k, y_true.size)
    order = np.argsort(-y_score, kind="stable")[:k]
    return float(np.count_nonzero(y_true[order] == 1) / k)


def recall_at_k(y_true: IntArray, y_score: FloatArray, k: int) -> float:
    """Fraction of all fraud caught within the top-K highest scores."""
    _validate(y_true, y_score)
    total_positives = int(np.count_nonzero(y_true == 1))
    if total_positives == 0:
        return float("nan")
    k = min(k, y_true.size)
    order = np.argsort(-y_score, kind="stable")[:k]
    return float(np.count_nonzero(y_true[order] == 1) / total_positives)


def select_threshold(y_true: IntArray, y_score: FloatArray) -> tuple[float, dict[str, float | int]]:
    """Choose the threshold maximising F1 on validation data.

    Ties are broken toward the **higher** threshold (fewer alerts), the
    conservative choice for analyst-review workloads. The returned dict
    reports the achieved F1 and selection counts.
    """
    _validate(y_true, y_score)
    best_threshold = float(np.unique(y_score)[0])
    best_f1 = -1.0
    best_metrics: dict[str, float | int] = {}
    for threshold in np.unique(y_score):
        candidate = binary_metrics(y_true, y_score, float(threshold))
        candidate_f1 = float(candidate["f1"])
        if candidate_f1 > best_f1 or (candidate_f1 == best_f1 and float(threshold) > best_threshold):
            best_f1 = candidate_f1
            best_threshold = float(threshold)
            best_metrics = candidate
    return best_threshold, {"f1": best_f1, "threshold": best_threshold, **best_metrics}
