"""Metrics, baselines and uncertainty.

Two rules enforced by this module:

1. Every result is reported with a confidence interval. A point estimate from
   137 antibodies is close to meaningless on its own.
2. Every model is compared against a trivial baseline. If you cannot beat
   "predict the training mean", you have not built a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class Result:
    """Metrics for one model on one split, with bootstrap intervals."""

    name: str
    metrics: dict[str, float]
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - display only
        parts = []
        for k, v in self.metrics.items():
            if k in self.intervals:
                lo, hi = self.intervals[k]
                parts.append(f"{k}={v:.3f} [{lo:.3f}, {hi:.3f}]")
            else:
                parts.append(f"{k}={v:.3f}")
        return f"{self.name}: " + ", ".join(parts)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Spearman, Pearson, RMSE and MAE.

    Spearman is listed first deliberately: for developability and fitness
    prediction you usually care about ranking candidates, not about absolute
    values, so rank correlation is the metric that matches the decision the
    model supports.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(np.unique(y_pred)) < 2 or len(np.unique(y_true)) < 2:
        spearman = pearson = 0.0
    else:
        spearman = float(stats.spearmanr(y_true, y_pred).statistic)
        pearson = float(stats.pearsonr(y_true, y_pred).statistic)

    residuals = y_true - y_pred
    return {
        "spearman": spearman,
        "pearson": pearson,
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mae": float(np.mean(np.abs(residuals))),
    }


def bootstrap_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = "spearman",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for one metric."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)

    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values.append(regression_metrics(y_true[idx], y_pred[idx])[metric])

    lo = float(np.percentile(values, 100 * alpha / 2))
    hi = float(np.percentile(values, 100 * (1 - alpha / 2)))
    return lo, hi


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    name: str,
    bootstrap_metrics: tuple[str, ...] = ("spearman",),
    seed: int = 0,
) -> Result:
    """Full evaluation of one set of predictions."""
    metrics = regression_metrics(y_true, y_pred)
    intervals = {
        m: bootstrap_interval(y_true, y_pred, metric=m, seed=seed)
        for m in bootstrap_metrics
    }
    return Result(name=name, metrics=metrics, intervals=intervals)


def trivial_baseline(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """Predict the training mean for every test item.

    Any model that does not clearly beat this is not worth reporting as a
    success. Include it in every results table.
    """
    return np.full(n_test, float(np.mean(y_train)))


def paired_bootstrap_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "spearman",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Is model A actually better than model B, or is the gap noise?

    Resamples test items and recomputes the difference in metric. If the
    interval contains zero, you cannot claim one model beats the other, and
    saying so plainly is what marks you out as careful.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    n = len(y_true)

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a = regression_metrics(y_true[idx], pred_a[idx])[metric]
        b = regression_metrics(y_true[idx], pred_b[idx])[metric]
        diffs.append(a - b)

    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return {
        "mean_difference": float(np.mean(diffs)),
        "ci_low": lo,
        "ci_high": hi,
        "significant": float(lo > 0 or hi < 0),
    }


def aggregate_folds(results: list[Result], name: str) -> Result:
    """Mean and spread of a metric across cross-validation folds."""
    if not results:
        raise ValueError("no results to aggregate")
    keys = results[0].metrics.keys()
    metrics, intervals = {}, {}
    for k in keys:
        vals = np.array([r.metrics[k] for r in results], dtype=float)
        metrics[k] = float(vals.mean())
        intervals[k] = (float(vals.min()), float(vals.max()))
    return Result(name=name, metrics=metrics, intervals=intervals)
