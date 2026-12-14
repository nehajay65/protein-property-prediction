"""Dataset loading and validation.

Phase 1: Jain et al. (2017) PNAS, 137 clinical-stage antibodies measured
across 12 biophysical assays. Download the supplementary tables from the paper
(doi:10.1073/pnas.1616408114) into data/raw/ and record where they came from in
data/README.md. Do not commit the raw files unless the licence allows it.

Phase 2: FLIP thermostability (https://benchmark.protein.properties,
github.com/J-SNACKKB/FLIP). FLIP ships its own splits, so use those as the
primary evaluation and your own clustering as a cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Jain et al. assay columns, grouped by what they measure. Check the exact
# column names against your downloaded file and correct them here once.
ASSAY_GROUPS: dict[str, list[str]] = {
    "self_association": ["AC-SINS", "CSI-BLI"],
    "nonspecificity": ["PSR", "BVP", "ELISA"],
    "thermostability": ["Tm", "T_agg"],
    "expression": ["HEK_titer"],
    "hydrophobicity": ["SMAC", "HIC", "SGAC-SINS"],
}

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class Dataset:
    """Sequences with one target property and optional metadata."""

    ids: list[str]
    sequences: list[str]
    targets: np.ndarray
    target_name: str
    metadata: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.sequences)

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"Dataset({self.target_name}: {len(self)} sequences, "
            f"target range [{self.targets.min():.2f}, {self.targets.max():.2f}])"
        )


def validate_sequences(sequences: list[str]) -> list[str]:
    """Raise on anything that is not a clean amino acid sequence.

    Silent data corruption is the most common cause of a model that will not
    learn. Fail loudly and early instead.
    """
    problems = []
    for i, seq in enumerate(sequences):
        if not seq:
            problems.append(f"row {i}: empty sequence")
            continue
        bad = set(seq.upper()) - set(AMINO_ACIDS)
        if bad:
            problems.append(f"row {i}: unexpected characters {sorted(bad)}")
    if problems:
        raise ValueError(
            "sequence validation failed:\n  " + "\n  ".join(problems[:20])
        )
    return [s.upper() for s in sequences]


def load_jain(
    path: str | Path,
    target: str,
    heavy_col: str = "VH",
    light_col: str = "VL",
    id_col: str = "Name",
) -> Dataset:
    """Load the Jain et al. developability table into a Dataset.

    Heavy and light variable domains are concatenated with a linker-free join,
    which is the usual simple representation for sequence-only models. If you
    later move to a paired encoder, change this one function and nothing else.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Jain et al. supplementary tables "
            "and record their provenance in data/README.md."
        )

    df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_excel(path)

    for col in (heavy_col, light_col, id_col, target):
        if col not in df.columns:
            raise KeyError(
                f"column {col!r} not in file. Available: {list(df.columns)}"
            )

    df = df.dropna(subset=[heavy_col, light_col, target]).reset_index(drop=True)
    sequences = validate_sequences(
        (df[heavy_col].astype(str) + df[light_col].astype(str)).tolist()
    )

    return Dataset(
        ids=df[id_col].astype(str).tolist(),
        sequences=sequences,
        targets=df[target].to_numpy(dtype=float),
        target_name=target,
        metadata=df,
    )


def load_flip(path: str | Path, target_col: str = "target") -> Dataset:
    """Load a FLIP-format CSV (columns: sequence, target, set, validation)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download from FLIP first.")

    df = pd.read_csv(path).dropna(subset=["sequence", target_col])
    sequences = validate_sequences(df["sequence"].astype(str).tolist())
    return Dataset(
        ids=[str(i) for i in range(len(df))],
        sequences=sequences,
        targets=df[target_col].to_numpy(dtype=float),
        target_name=target_col,
        metadata=df,
    )


def make_synthetic(
    n: int = 120,
    seed: int = 0,
    n_families: int | None = None,
    family_mutations: int = 4,
) -> Dataset:
    """Synthetic sequences with a learnable signal, for testing the pipeline.

    Lets you verify that every module works before you have downloaded
    anything. The target is a noisy function of hydrophobic residue content,
    so a working model should reach a clear positive Spearman.

    ``n_families`` makes the data behave like a real antibody or protein
    dataset: sequences arrive in closely related families rather than
    independently. This is what makes random splits dangerous, so leave it set
    when you want the smoke test to demonstrate leakage. With ``n_families``
    set to None every sequence is independent and no split leaks.
    """
    rng = np.random.default_rng(seed)
    sequences, targets, family_ids = [], [], []

    def score(seq: str) -> float:
        hydrophobic = sum(seq.count(a) for a in "AILMFWVY") / len(seq)
        return 10 * hydrophobic + rng.normal(0, 0.3)

    if n_families is None:
        for i in range(n):
            length = int(rng.integers(100, 130))
            seq = "".join(rng.choice(list(AMINO_ACIDS), size=length))
            sequences.append(seq)
            targets.append(score(seq))
            family_ids.append(i)
    else:
        per_family = max(1, n // n_families)
        for family in range(n_families):
            length = int(rng.integers(100, 130))
            parent = list(rng.choice(list(AMINO_ACIDS), size=length))
            for _ in range(per_family):
                child = parent.copy()
                for pos in rng.choice(length, size=family_mutations, replace=False):
                    child[pos] = rng.choice(list(AMINO_ACIDS))
                seq = "".join(child)
                sequences.append(seq)
                targets.append(score(seq))
                family_ids.append(family)

    return Dataset(
        ids=[f"synth_{i}" for i in range(len(sequences))],
        sequences=sequences,
        targets=np.array(targets),
        target_name="synthetic_hydrophobicity",
        metadata=pd.DataFrame({"true_family": family_ids}),
    )
