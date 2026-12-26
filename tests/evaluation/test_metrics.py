"""Unit tests for the evaluation metrics on hand-checkable toy cases."""

from __future__ import annotations

import numpy as np
import pytest

from graphshield.evaluation import (
    binary_metrics,
    confusion_at,
    pr_auc,
    precision_at_k,
    recall_at_k,
    roc_auc,
    select_threshold,
)

# Toy case used throughout: two frauds ranked 0.9 and 0.3,
# two normals ranked 0.4 and 0.1.
Y_TRUE = np.array([0, 0, 1, 1], dtype=np.int64)
Y_SCORE = np.array([0.1, 0.4, 0.3, 0.9], dtype=np.float64)


def test_confusion_counts_hand_computed() -> None:
    """Threshold 0.5 flags only the 0.9 score: tp=1, fp=0, fn=1, tn=2."""
    counts = confusion_at(Y_TRUE, Y_SCORE, 0.5)
    assert (counts.true_positives, counts.false_positives) == (1, 0)
    assert (counts.false_negatives, counts.true_negatives) == (1, 2)
    assert counts.total == 4


def test_binary_metrics_hand_computed() -> None:
    """precision=1.0, recall=0.5, F1=2/3, FPR=0 at threshold 0.5."""
    metrics = binary_metrics(Y_TRUE, Y_SCORE, 0.5)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["fpr"] == pytest.approx(0.0)


def test_pr_auc_matches_hand_computed_average_precision() -> None:
    """Ranked order 0.9, 0.4, 0.3, 0.1 gives AP = 1/2 + (2/3)(1/2) = 5/6."""
    assert pr_auc(Y_TRUE, Y_SCORE) == pytest.approx(5 / 6)


def test_pr_auc_is_nan_without_positives() -> None:
    """AP is undefined when the split has no fraud."""
    y = np.zeros(4, dtype=np.int64)
    assert np.isnan(pr_auc(y, Y_SCORE))


def test_roc_auc_hand_computed() -> None:
    """Pairs: 0.3>0.1, 0.3<0.4, 0.9 beats both -> U=3, AUC=0.75."""
    assert roc_auc(Y_TRUE, Y_SCORE) == pytest.approx(0.75)


def test_roc_auc_counts_ties_as_half() -> None:
    """A positive tied with a negative contributes 0.5 to the U statistic."""
    y = np.array([1, 0, 0, 1], dtype=np.int64)
    scores = np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float64)
    assert roc_auc(y, scores) == pytest.approx(0.875)


def test_precision_and_recall_at_k() -> None:
    """Top-2 = {0.9 fraud, 0.4 normal}: P@2 = 0.5, R@2 = 0.5."""
    assert precision_at_k(Y_TRUE, Y_SCORE, 2) == pytest.approx(0.5)
    assert recall_at_k(Y_TRUE, Y_SCORE, 2) == pytest.approx(0.5)


def test_k_larger_than_sample_is_clamped() -> None:
    """K beyond the sample size reviews everything: P@K = prevalence."""
    assert precision_at_k(Y_TRUE, Y_SCORE, 100) == pytest.approx(0.5)


def test_select_threshold_prefers_higher_threshold_on_ties() -> None:
    """Two thresholds both give F1=1.0; the conservative (higher) wins."""
    y = np.array([1, 0], dtype=np.int64)
    scores = np.array([0.7, 0.3], dtype=np.float64)
    threshold, info = select_threshold(y, scores)
    assert threshold == pytest.approx(0.7)
    assert info["f1"] == pytest.approx(1.0)


def test_select_threshold_picks_best_f1() -> None:
    """The threshold separating the classes cleanly beats both extremes."""
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float64)
    threshold, _ = select_threshold(y, scores)
    assert threshold == pytest.approx(0.6)
    metrics = binary_metrics(y, scores, threshold)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_shape_mismatch_raises() -> None:
    """Labels and scores must describe the same number of rows."""
    with pytest.raises(ValueError, match="shape mismatch"):
        pr_auc(Y_TRUE, Y_SCORE[:2])


def test_empty_sample_raises() -> None:
    """Empty evaluation inputs are rejected loudly."""
    empty = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError, match="empty"):
        binary_metrics(empty, np.zeros(0), 0.5)
