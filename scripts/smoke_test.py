"""End-to-end check on synthetic data. No downloads, no GPU, no torch.

Run this first, and run it again whenever you change the pipeline:

    PYTHONPATH=src python scripts/smoke_test.py

If it prints a results table, every module works and you can start plugging in
real data with confidence that failures are data problems, not code problems.
"""

from ppp.data import make_synthetic
from ppp.experiment import format_table, run_comparison
from ppp.models import composition_features, forest_model, ridge_model


def main() -> None:
    # 30 families of 5 near-identical sequences each, which is how real
    # antibody and protein datasets are actually shaped.
    dataset = make_synthetic(n=150, seed=0, n_families=30)
    print(dataset)

    features = {"composition": composition_features(dataset.sequences)}
    factories = {"ridge": ridge_model, "forest": forest_model}

    comparison = run_comparison(
        dataset,
        feature_sets=features,
        model_factories=factories,
        identity_threshold=0.9,
        n_folds=5,
    )

    print()
    print(format_table(comparison))
    print()
    print("Detailed results, clustered split:")
    for result in comparison["results"]["clustered"]:
        print(" ", result)


if __name__ == "__main__":
    main()
