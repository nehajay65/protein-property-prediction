"""Tests for metrics and uncertainty estimates."""

import numpy as np
import pytest

from ppp.evaluate import (
    bootstrap_interval,
    evaluate,
    paired_bootstrap_difference,
    regression_metrics,
    trivial_baseline,
)


def test_perfect_prediction_scores_one():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = regression_metrics(y, y)
    assert m["spearman"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(0.0)


def test_reversed_prediction_scores_minus_one():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = regression_metrics(y, y[::-1])
    assert m["spearman"] == pytest.approx(-1.0)


def test_constant_prediction_gives_zero_correlation():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, np.full(4, 2.5))
    assert m["spearman"] == 0.0


def test_trivial_baseline_predicts_the_training_mean():
    y_train = np.array([1.0, 2.0, 3.0])
    preds = trivial_baseline(y_train, n_test=4)
    assert preds.shape == (4,)
    assert np.allclose(preds, 2.0)


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.normal(size=100)
    pred = y + rng.normal(scale=0.5, size=100)
    point = regression_metrics(y, pred)["spearman"]
    lo, hi = bootstrap_interval(y, pred, n_boot=300, seed=0)
    assert lo < point < hi


def test_bootstrap_interval_is_wider_for_small_samples():
    rng = np.random.default_rng(1)
    big_y = rng.normal(size=300)
    big_p = big_y + rng.normal(scale=0.5, size=300)
    small_y, small_p = big_y[:20], big_p[:20]

    wide = np.subtract(*reversed(bootstrap_interval(small_y, small_p, n_boot=300)))
    narrow = np.subtract(*reversed(bootstrap_interval(big_y, big_p, n_boot=300)))
    assert wide > narrow


def test_identical_models_show_no_significant_difference():
    rng = np.random.default_rng(2)
    y = rng.normal(size=80)
    pred = y + rng.normal(scale=0.5, size=80)
    out = paired_bootstrap_difference(y, pred, pred, n_boot=200, seed=0)
    assert out["significant"] == 0.0
    assert out["mean_difference"] == pytest.approx(0.0, abs=1e-9)


def test_clearly_better_model_is_flagged_significant():
    rng = np.random.default_rng(3)
    y = rng.normal(size=200)
    good = y + rng.normal(scale=0.2, size=200)
    bad = rng.normal(size=200)
    out = paired_bootstrap_difference(y, good, bad, n_boot=300, seed=0)
    assert out["significant"] == 1.0
    assert out["ci_low"] > 0


def test_result_carries_intervals():
    rng = np.random.default_rng(4)
    y = rng.normal(size=50)
    res = evaluate(y, y + rng.normal(scale=0.3, size=50), name="demo")
    assert "spearman" in res.metrics
    assert "spearman" in res.intervals
