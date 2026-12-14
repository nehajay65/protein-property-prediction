"""Tests for the splitting logic.

These matter more than they look. A silent bug in clustering would make every
downstream result wrong in the flattering direction, which is exactly the kind
of error nobody catches by eye.
"""

import numpy as np
import pytest

from ppp.splits import (
    cluster_kfold,
    greedy_cluster,
    leakage_report,
    random_kfold,
    sequence_identity,
)


def test_identity_of_identical_sequences_is_one():
    assert sequence_identity("ACDEFG", "ACDEFG") == pytest.approx(1.0)


def test_identity_of_disjoint_sequences_is_zero():
    assert sequence_identity("AAAA", "CCCC") == pytest.approx(0.0)


def test_identity_penalises_length_difference():
    # Half the longer sequence matches, so identity should be 0.5.
    assert sequence_identity("ACDE", "ACDEFGHI") == pytest.approx(0.5)


def test_identity_handles_empty():
    assert sequence_identity("", "ACDE") == 0.0


def test_near_duplicates_cluster_together():
    seqs = ["ACDEFGHIKL", "ACDEFGHIKM", "WWWWWWWWWW"]
    labels = greedy_cluster(seqs, threshold=0.8)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_every_sequence_gets_a_cluster():
    seqs = [f"ACDEFGHIK{a}" for a in "LMNPQRSTVW"]
    labels = greedy_cluster(seqs, threshold=0.95)
    assert (labels >= 0).all()
    assert len(labels) == len(seqs)


def test_cluster_folds_never_split_a_cluster():
    labels = np.repeat(np.arange(10), 5)
    for split in cluster_kfold(labels, n_folds=5, seed=0):
        train_clusters = set(labels[split.train_idx])
        test_clusters = set(labels[split.test_idx])
        assert not (train_clusters & test_clusters)


def test_cluster_folds_cover_every_item_exactly_once():
    labels = np.repeat(np.arange(12), 4)
    seen = np.zeros(len(labels), dtype=int)
    for split in cluster_kfold(labels, n_folds=4, seed=1):
        seen[split.test_idx] += 1
    assert (seen == 1).all()


def test_train_and_test_are_disjoint():
    labels = np.repeat(np.arange(10), 3)
    for split in cluster_kfold(labels, n_folds=5, seed=2):
        assert not (set(split.train_idx) & set(split.test_idx))


def test_clustered_split_leaks_less_than_random():
    """The core claim of the whole project, as an executable assertion."""
    rng = np.random.default_rng(0)
    seqs = []
    for _ in range(25):
        base = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=60))
        seqs.append(base)
        # a near-duplicate of each base sequence
        mutated = list(base)
        mutated[0] = "A" if mutated[0] != "A" else "C"
        seqs.append("".join(mutated))

    labels = greedy_cluster(seqs, threshold=0.9)
    clustered = next(iter(cluster_kfold(labels, n_folds=5, seed=0)))
    randomised = next(iter(random_kfold(len(seqs), n_folds=5, seed=0)))

    c = leakage_report(seqs, clustered, threshold=0.9)["fraction_leaked"]
    r = leakage_report(seqs, randomised, threshold=0.9)["fraction_leaked"]

    assert c == 0.0
    assert r > c
