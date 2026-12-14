"""Similarity-aware data splitting.

The single most important module in this repository.

Random train/test splits inflate performance on biological sequence data,
because near-duplicate sequences end up on both sides of the split and the
model is rewarded for memorising rather than generalising. Every split here
groups sequences by similarity first, then assigns whole clusters to folds.

Always report the random-split result alongside the clustered one. The gap
between them is a measurement of how much a naive evaluation would have
misled you, and it is usually the most informative figure in a project.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np


def sequence_identity(a: str, b: str) -> float:
    """Fraction of identical residues under a simple ungapped comparison.

    Adequate for sets of closely related sequences of similar length, such as
    antibody variable domains. For divergent sequences or anything above a few
    thousand records, cluster with MMseqs2 instead and pass the resulting
    labels to ``cluster_split``; see ``mmseqs_clusters`` below.
    """
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    matches = sum(1 for i in range(n) if a[i] == b[i])
    return matches / max(len(a), len(b))


def greedy_cluster(sequences: Sequence[str], threshold: float = 0.9) -> np.ndarray:
    """Assign each sequence to a cluster using greedy single-linkage.

    Returns an integer cluster label per sequence. Sequences sharing at least
    ``threshold`` identity with a cluster representative join that cluster.

    This is O(n * k) in the number of clusters and is fine up to a few thousand
    sequences. Beyond that, use MMseqs2.
    """
    labels = np.full(len(sequences), -1, dtype=int)
    representatives: list[tuple[int, str]] = []

    order = np.argsort([-len(s) for s in sequences])  # longest first
    for idx in order:
        seq = sequences[idx]
        for label, rep in representatives:
            if sequence_identity(seq, rep) >= threshold:
                labels[idx] = label
                break
        else:
            label = len(representatives)
            representatives.append((label, seq))
            labels[idx] = label
    return labels


def mmseqs_clusters(fasta_path: str, min_seq_id: float = 0.9) -> dict[str, int]:
    """Placeholder for MMseqs2-based clustering on larger datasets.

    Implement this when you move to phase 2 (FLIP thermostability). The shell
    call is roughly:

        mmseqs easy-cluster input.fasta out tmp --min-seq-id 0.9 -c 0.8

    then parse ``out_cluster.tsv`` into {sequence_id: cluster_index}.

    Raising here rather than silently falling back keeps an unimplemented path
    from quietly producing a random split.
    """
    raise NotImplementedError(
        "MMseqs2 clustering is not implemented yet. Use greedy_cluster for "
        "small datasets, or implement this before running on FLIP."
    )


@dataclass
class Split:
    """One train/test partition, with the cluster labels that produced it."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    name: str

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"Split({self.name}: {len(self.train_idx)} train, "
            f"{len(self.test_idx)} test)"
        )


def cluster_kfold(
    cluster_labels: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> Iterator[Split]:
    """Yield k folds in which no cluster is split across train and test.

    Clusters are shuffled and dealt into folds largest-first, which keeps fold
    sizes closer to equal than naive round-robin when cluster sizes vary.
    """
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(cluster_labels, return_counts=True)

    shuffled = rng.permutation(len(unique))
    unique, counts = unique[shuffled], counts[shuffled]
    order = np.argsort(-counts)

    fold_of_cluster: dict[int, int] = {}
    fold_sizes = np.zeros(n_folds, dtype=int)
    for i in order:
        target = int(np.argmin(fold_sizes))
        fold_of_cluster[int(unique[i])] = target
        fold_sizes[target] += counts[i]

    assignment = np.array([fold_of_cluster[int(c)] for c in cluster_labels])
    for fold in range(n_folds):
        test_idx = np.where(assignment == fold)[0]
        train_idx = np.where(assignment != fold)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield Split(train_idx, test_idx, name=f"cluster_fold_{fold}")


def random_kfold(n: int, n_folds: int = 5, seed: int = 0) -> Iterator[Split]:
    """Naive random k-fold. Included so you can quantify the optimism it causes.

    Never report this as your headline result. Report it next to the clustered
    result to show the size of the gap.
    """
    rng = np.random.default_rng(seed)
    assignment = rng.integers(0, n_folds, size=n)
    for fold in range(n_folds):
        test_idx = np.where(assignment == fold)[0]
        train_idx = np.where(assignment != fold)[0]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield Split(train_idx, test_idx, name=f"random_fold_{fold}")


def leakage_report(
    sequences: Sequence[str],
    split: Split,
    threshold: float = 0.9,
) -> dict[str, float]:
    """Measure how much near-duplicate leakage a split actually contains.

    Returns the fraction of test sequences that have at least one training
    sequence above ``threshold`` identity. For a clustered split this should be
    zero; for a random split on antibody data it is often alarmingly high, and
    that number belongs in your write-up.
    """
    train_seqs = [sequences[i] for i in split.train_idx]
    leaked = 0
    for i in split.test_idx:
        q = sequences[i]
        if any(sequence_identity(q, t) >= threshold for t in train_seqs):
            leaked += 1
    n_test = len(split.test_idx)
    return {
        "n_test": float(n_test),
        "n_leaked": float(leaked),
        "fraction_leaked": leaked / n_test if n_test else 0.0,
    }
