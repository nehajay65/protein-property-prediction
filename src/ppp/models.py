"""Baselines and prediction heads.

Order of work, which is also the order of this file:

1. Composition baseline. Amino acid frequencies plus ridge regression. Cheap,
   interpretable, and on small datasets it is often hard to beat.
2. Frozen-embedding head. ESM-2 embeddings plus a linear or shallow model.
   This is the strong baseline that phase 1 is built around.
3. Fine-tuned model (phase 2 only). Worth doing once you have a dataset large
   enough to support it, and worth reporting even when it loses.

The FLIP2 benchmark (ICML 2026) found that simpler models often matched or
beat fine-tuned protein language models. Treat step 3 as a hypothesis to test,
not a foregone conclusion.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydropathy, for the interpretable feature set.
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}


def composition_features(sequences: list[str]) -> np.ndarray:
    """Amino acid composition plus a few biophysical descriptors.

    Twenty frequencies, mean hydropathy, net charge, charge density and
    length. Every feature here is something a protein scientist can reason
    about, which makes error analysis possible.
    """
    rows = []
    for seq in sequences:
        n = max(len(seq), 1)
        comp = [seq.count(a) / n for a in AMINO_ACIDS]
        hydropathy = sum(HYDROPATHY.get(a, 0.0) for a in seq) / n
        charge = sum(CHARGE.get(a, 0.0) for a in seq)
        rows.append(comp + [hydropathy, charge, charge / n, float(n)])
    return np.asarray(rows, dtype=float)


def ridge_model(alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)) -> Pipeline:
    """Standardised ridge regression with alpha chosen by inner CV.

    Note the inner CV: hyperparameters must be selected inside the training
    fold, never on the test fold. Doing otherwise is a subtle form of leakage
    that reviewers look for.
    """
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas)),
        ]
    )


def forest_model(n_estimators: int = 500, seed: int = 0) -> Pipeline:
    """Random forest, for comparison and for permutation importance."""
    return Pipeline(
        [
            (
                "forest",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
        ]
    )


def embedding_head(alpha: float = 1.0) -> Pipeline:
    """Linear head on frozen embeddings.

    Deliberately simple. With 137 training examples and a 1280-dimensional
    embedding you are in the regime where regularised linear models win and
    anything deeper overfits. Start here, and only add capacity if the
    learning curve says the data supports it.
    """
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def learning_curve_sizes(n_train: int, steps: int = 6) -> list[int]:
    """Training-set sizes for a learning curve.

    Run this before reaching for a bigger model. If the curve has flattened,
    more capacity will not help and more data will; if it is still climbing,
    the opposite. This one figure prevents a great deal of wasted effort.
    """
    smallest = max(10, n_train // 10)
    return [
        int(s) for s in np.unique(np.linspace(smallest, n_train, steps).astype(int))
    ]
