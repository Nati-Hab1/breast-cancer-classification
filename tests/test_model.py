"""Unit tests for the model factory in src.model."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.model import make_model


def test_none_penalty_disables_regularization():
    model = make_model("none", lam=0.0, n_rows=455)

    assert isinstance(model, LogisticRegression)
    assert model.alpha == 0
    assert model.solver == "lbfgs"
    assert model.max_iter == 5000
    assert model.fit_intercept is True


def test_l2_penalty_scales_alpha_with_rows():
    lam, n_rows = 0.003, 364
    model = make_model("L2", lam=lam, n_rows=n_rows)

    assert isinstance(model, LogisticRegression)
    assert model.alpha == pytest.approx(2 * lam * n_rows)
    assert model.l1_ratio == 0
    assert model.solver == "lbfgs"
    assert model.max_iter == 5000


def test_l1_penalty_scales_alpha_with_rows():
    lam, n_rows = 0.003, 364
    model = make_model("L1", lam=lam, n_rows=n_rows)

    assert isinstance(model, LogisticRegression)
    assert model.alpha == pytest.approx(lam * n_rows)
    assert model.l1_ratio == 1
    assert model.solver == "newton-cd"
    assert model.max_iter == 5000


@pytest.mark.parametrize("l1_ratio", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_elastic_net_converts_lam_and_l1_ratio(l1_ratio):
    lam, n_rows = 0.01, 200
    expected_a = lam * l1_ratio * n_rows
    expected_b = 2 * lam * (1 - l1_ratio) * n_rows

    model = make_model("Elastic Net", lam=lam, n_rows=n_rows, l1_ratio=l1_ratio)

    assert isinstance(model, LogisticRegression)
    assert model.alpha == pytest.approx(expected_a + expected_b)
    assert model.l1_ratio == pytest.approx(expected_a / (expected_a + expected_b))
    assert model.solver == "saga"
    assert model.random_state == 42
    assert model.tol == 1e-5
    assert model.max_iter == 50_000


def test_unknown_penalty_raises_value_error():
    with pytest.raises(ValueError, match="unknown penalty"):
        make_model("ridge", lam=0.01, n_rows=100)


def test_l1_model_sets_irrelevant_weight_to_exact_zero():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] > 0).astype(int)

    model = make_model("L1", lam=0.2, n_rows=len(y)).fit(X, y)

    assert (model.coef_ == 0).any()
