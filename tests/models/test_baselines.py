"""Tests for the Phase 5 baseline models on small synthetic frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from graphshield.models.baselines import MlpBaseline, RuleBaseline, XgbBaseline, feature_matrix

N_ROWS = 800
N_FEATURES = 8
FEATURE_NAMES = tuple(f"feat_{i}" for i in range(N_FEATURES))


def _synthetic_data(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Small imbalanced synthetic problem with a learnable signal.

    The first feature carries a shifted mean for fraud rows so any sane
    learner beats the rule baseline's floor.
    """
    rng = np.random.default_rng(seed)
    n_features = N_FEATURES
    x = rng.normal(size=(N_ROWS, n_features))
    y = (rng.random(N_ROWS) < 0.05).astype(np.int64)
    x[y == 1, 0] += 2.5  # fraud signal in feature 0
    frame = pd.DataFrame(x, columns=list(FEATURE_NAMES))
    return frame, frame, y, y


def _rule_frame() -> pd.DataFrame:
    """Frame carrying exactly the two columns the rule baseline reads."""
    return pd.DataFrame(
        {
            "acct_tx_count_1h": [0.0, 3.0, 6.0, 100.0],
            "acct_shared_device_count_hist": [0.0, 1.0, 3.0, 50.0],
        }
    )


def test_rule_baseline_scores_are_capped_and_explainable() -> None:
    """Score = mean of capped sub-signals; caps clamp at 1.0."""
    model = RuleBaseline(velocity_cap=5, shared_device_cap=3)
    scores = model.predict_proba(_rule_frame())
    # Row 1: (3/5 + 1/3) / 2 = 0.4667; rows 2-3 saturate both caps.
    assert scores[0] == pytest.approx(0.0)
    assert scores[1] == pytest.approx(0.4667, abs=1e-3)
    assert scores[2] == pytest.approx(1.0)
    assert scores[3] == pytest.approx(1.0)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_rule_baseline_roundtrip(tmp_path: Path) -> None:
    """Saved caps restore identical behaviour."""
    model = RuleBaseline(velocity_cap=4, shared_device_cap=2)
    model.save(tmp_path)
    loaded = RuleBaseline.load(tmp_path)
    frame = _rule_frame()
    np.testing.assert_allclose(loaded.predict_proba(frame), model.predict_proba(frame))


def test_feature_matrix_selects_contract_columns() -> None:
    """Only the requested columns, in order, survive selection."""
    frame = pd.DataFrame({"b": [1], "a": [2], "c": [3]})
    out = feature_matrix(frame, ("a", "b"))
    assert list(out.columns) == ["a", "b"]


def test_feature_matrix_missing_column_raises() -> None:
    """A missing contract column is a hard error, not a silent skip."""
    frame = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="missing feature columns"):
        feature_matrix(frame, ("a", "zzz"))


def test_xgboost_learns_and_roundtrips(tmp_path: Path) -> None:
    """XGBoost beats random scores on the synthetic signal and reloads."""
    x, _, y, _ = _synthetic_data()
    model = XgbBaseline(params={"n_estimators": 60, "max_depth": 3, "learning_rate": 0.1}, seed=42)
    model.fit(x, y)
    scores = model.predict_proba(x)
    assert scores.shape == (N_ROWS,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    # The fraud signal must be visible: mean fraud score > mean normal score.
    assert scores[y == 1].mean() > scores[y == 0].mean()

    model.save(tmp_path)
    loaded = XgbBaseline.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(x), scores, rtol=1e-6)


def test_mlp_learns_and_is_reproducible(tmp_path: Path) -> None:
    """Two seeds-equal fits give identical scores; save/load matches."""
    x, _, y, _ = _synthetic_data()
    params = {"hidden_dims": [16], "max_epochs": 8, "patience": 4, "batch_size": 128}
    model = MlpBaseline(params=params, seed=123)
    model.fit(x, y)
    scores = model.predict_proba(x)
    assert scores.shape == (N_ROWS,)
    assert scores.min() >= 0.0 and scores.max() <= 1.0

    twin = MlpBaseline(params=params, seed=123)
    twin.fit(x, y)
    np.testing.assert_allclose(twin.predict_proba(x), scores, atol=1e-6)

    model.save(tmp_path)
    loaded = MlpBaseline.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(x), scores, atol=1e-6)


def test_mlp_unfitted_raises() -> None:
    """Predicting before fitting fails loudly."""
    model = MlpBaseline(params={"max_epochs": 1})
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(pd.DataFrame(np.zeros((2, 2)), columns=["a", "b"]))
