"""The experiment loop that ties everything together.

One function, ``run_comparison``, produces the table that is the point of the
whole project: every model, under both a clustered and a random split, with
confidence intervals and a leakage measurement.
"""

from __future__ import annotations

import numpy as np

from ppp.data import Dataset
from ppp.evaluate import Result, aggregate_folds, evaluate, trivial_baseline
from ppp.splits import cluster_kfold, greedy_cluster, leakage_report, random_kfold


def run_cv(
    features: np.ndarray,
    targets: np.ndarray,
    splits: list,
    model_factory,
    name: str,
) -> Result:
    """Fit and score a model across folds, refitting from scratch each time."""
    fold_results = []
    for split in splits:
        model = model_factory()
        model.fit(features[split.train_idx], targets[split.train_idx])
        preds = model.predict(features[split.test_idx])
        fold_results.append(
            evaluate(targets[split.test_idx], preds, name=f"{name}/{split.name}")
        )
    return aggregate_folds(fold_results, name=name)


def run_baseline_cv(
    targets: np.ndarray, splits: list, name: str = "trivial (train mean)"
) -> Result:
    """Score the predict-the-mean baseline across the same folds."""
    fold_results = []
    for split in splits:
        preds = trivial_baseline(targets[split.train_idx], len(split.test_idx))
        fold_results.append(
            evaluate(targets[split.test_idx], preds, name=f"{name}/{split.name}")
        )
    return aggregate_folds(fold_results, name=name)


def run_comparison(
    dataset: Dataset,
    feature_sets: dict[str, np.ndarray],
    model_factories: dict[str, callable],
    identity_threshold: float = 0.9,
    n_folds: int = 5,
    seed: int = 0,
) -> dict:
    """Compare every feature set and model under clustered and random splits.

    Returns a dict with results and the leakage report. Put the leakage number
    in your write-up: it is the evidence that the clustered split was
    necessary rather than decorative.
    """
    clusters = greedy_cluster(dataset.sequences, threshold=identity_threshold)
    clustered = list(cluster_kfold(clusters, n_folds=n_folds, seed=seed))
    random_splits = list(random_kfold(len(dataset), n_folds=n_folds, seed=seed))

    leakage = {
        "clustered": leakage_report(
            dataset.sequences, clustered[0], identity_threshold
        ),
        "random": leakage_report(
            dataset.sequences, random_splits[0], identity_threshold
        ),
    }

    results: dict[str, list[Result]] = {"clustered": [], "random": []}
    for split_name, split_list in (
        ("clustered", clustered),
        ("random", random_splits),
    ):
        results[split_name].append(run_baseline_cv(dataset.targets, split_list))
        for fname, features in feature_sets.items():
            for mname, factory in model_factories.items():
                results[split_name].append(
                    run_cv(
                        features,
                        dataset.targets,
                        split_list,
                        factory,
                        name=f"{fname} + {mname}",
                    )
                )

    return {
        "results": results,
        "leakage": leakage,
        "n_clusters": int(len(np.unique(clusters))),
        "n_sequences": len(dataset),
    }


def format_table(comparison: dict, metric: str = "spearman") -> str:
    """Render the comparison as a markdown table for your README."""
    lines = [
        f"| Model | Clustered split {metric} | Random split {metric} | Optimism |",
        "| --- | --- | --- | --- |",
    ]
    clustered = {r.name: r for r in comparison["results"]["clustered"]}
    randomised = {r.name: r for r in comparison["results"]["random"]}

    for name, res in clustered.items():
        c = res.metrics[metric]
        r = randomised[name].metrics[metric] if name in randomised else float("nan")
        lines.append(f"| {name} | {c:.3f} | {r:.3f} | {r - c:+.3f} |")

    leak = comparison["leakage"]
    lines.append("")
    lines.append(
        f"Near-duplicate leakage into the test fold: "
        f"{leak['clustered']['fraction_leaked']:.1%} (clustered) vs "
        f"{leak['random']['fraction_leaked']:.1%} (random). "
        f"{comparison['n_clusters']} clusters from "
        f"{comparison['n_sequences']} sequences."
    )
    return "\n".join(lines)
