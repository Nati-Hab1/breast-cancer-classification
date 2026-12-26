"""Regression tests for the project's evaluation metrics."""

import numpy as np

from src.metrics import evaluate, log_loss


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
