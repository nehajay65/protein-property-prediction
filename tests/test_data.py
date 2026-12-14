"""Tests for data loading and validation."""

import numpy as np
import pytest

from ppp.data import make_synthetic, validate_sequences
from ppp.models import composition_features


def test_validate_accepts_clean_sequences():
    out = validate_sequences(["acde", "FGHIK"])
    assert out == ["ACDE", "FGHIK"]


def test_validate_rejects_unknown_characters():
    with pytest.raises(ValueError, match="unexpected characters"):
        validate_sequences(["ACDE", "ACXZ1"])


def test_validate_rejects_empty_sequence():
    with pytest.raises(ValueError, match="empty sequence"):
        validate_sequences(["ACDE", ""])


def test_synthetic_dataset_has_expected_shape():
    ds = make_synthetic(n=40, seed=0)
    assert len(ds) == 40
    assert ds.targets.shape == (40,)
    assert len(ds.ids) == 40


def test_synthetic_dataset_is_reproducible():
    a = make_synthetic(n=20, seed=7)
    b = make_synthetic(n=20, seed=7)
    assert a.sequences == b.sequences
    assert np.allclose(a.targets, b.targets)


def test_composition_features_have_expected_width():
    # 20 amino acid frequencies plus 4 descriptors.
    feats = composition_features(["ACDEFGHIKL", "WWWWWWWWWW"])
    assert feats.shape == (2, 24)


def test_composition_frequencies_sum_to_one():
    feats = composition_features(["ACDEFGHIKLMNPQRSTVWY"])
    assert feats[0, :20].sum() == pytest.approx(1.0)
