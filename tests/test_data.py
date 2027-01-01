"""Unit tests for dataset loading and splitting in src.data."""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.data import SPLIT_SEED, dev_test_split, load_frame


def test_load_frame_returns_expected_shapes_and_no_missing_values():
    X, y = load_frame()

    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape == (569, 30)
    assert y.shape == (569,)
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_load_frame_encodes_malignant_as_positive_class():
    X, y = load_frame()
    raw = load_breast_cancer(as_frame=True)

    assert y.name == "malignant"
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == 212
    assert int((y == 0).sum()) == 357
    np.testing.assert_array_equal(y.to_numpy(), (raw.target == 0).astype(int).to_numpy())
    pd.testing.assert_frame_equal(X, raw.data)


def test_dev_test_split_is_stratified_and_deterministic():
    first = dev_test_split()
    second = dev_test_split()
    X_dev, X_test, y_dev, y_test = first

    assert SPLIT_SEED == 42
    assert all(isinstance(arr, np.ndarray) for arr in first)
    assert X_dev.shape == (455, 30)
    assert X_test.shape == (114, 30)
    assert y_dev.shape == (455,)
    assert y_test.shape == (114,)
    assert int(y_dev.sum()) == 170
    assert int(y_test.sum()) == 42
    assert abs(y_dev.mean() - y_test.mean()) < 0.01

    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_dev_test_split_partitions_all_rows_without_overlap():
    X_all, _ = load_frame()
    X_dev, X_test, _, _ = dev_test_split()

    combined = sorted(map(tuple, np.vstack([X_dev, X_test])))
    original = sorted(map(tuple, X_all.to_numpy()))

    assert combined == original
    assert len(set(combined)) == len(original)
