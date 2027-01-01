"""Regression tests for the project's evaluation metrics."""

import numpy as np
import pytest

from src.metrics import evaluate, log_loss, log_loss_per_sample


def test_log_loss_is_near_zero_for_perfect_predictions():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.0, 1.0, 0.0, 1.0])

    assert log_loss(y, probabilities) < 1e-10


def test_log_loss_penalizes_confident_wrong_predictions():
    y = np.array([0, 1])

    assert log_loss(y, np.array([0.1, 0.9])) < log_loss(y, np.array([0.9, 0.1]))


def test_evaluate_returns_expected_metrics():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    result = evaluate(y, probabilities)

    assert set(result) == {
        "log_loss",
        "brier",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    }
    assert result["accuracy"] == 1.0
    assert result["recall"] == 1.0
    assert result["roc_auc"] == 1.0


def test_log_loss_per_sample_clips_extreme_probabilities():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.0, 1.0, 1.0, 0.0])

    losses = log_loss_per_sample(y, probabilities)

    assert losses.shape == y.shape
    assert np.all(np.isfinite(losses))
    np.testing.assert_allclose(
        losses,
        [
            -np.log(1 - 1e-12),
            -np.log(1 - 1e-12),
            -np.log(1 - (1 - 1e-12)),
            -np.log(1e-12),
        ],
    )


def test_log_loss_matches_mean_of_per_sample_loss():
    y = np.array([0, 1, 1, 0])
    probabilities = np.array([0.1, 0.8, 0.3, 0.6])

    assert log_loss(y, probabilities) == pytest.approx(
        float(log_loss_per_sample(y, probabilities).mean())
    )


def test_evaluate_uses_half_as_inclusive_threshold():
    y = np.array([0, 1])
    probabilities = np.array([0.49, 0.5])

    result = evaluate(y, probabilities)

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_evaluate_sets_precision_to_zero_when_no_positives_predicted():
    y = np.array([0, 1])
    probabilities = np.array([0.1, 0.2])

    result = evaluate(y, probabilities)

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_evaluate_computes_exact_brier_and_f1():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.2, 0.6, 0.4, 0.8])

    result = evaluate(y, probabilities)

    assert result["brier"] == pytest.approx((0.04 + 0.36 + 0.36 + 0.04) / 4)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
