"""Check the experiment files consumed by the notebook and reproduce the test scores."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from experiments.run_experiments import FOLDS, REPEATS, SETTINGS
from src.data import dev_test_split
from src.metrics import evaluate
from src.model import make_model

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_coverage_and_summary():
    folds = pd.read_csv(ROOT / "experiments/folds.csv")
    expected = {(p, lam, r, f) for p, lam in SETTINGS
                for r in range(REPEATS) for f in range(FOLDS)}
    assert len(folds) == len(expected)
    assert set(folds[["penalty", "lam", "repeat", "fold"]].itertuples(
        index=False, name=None)) == expected
    grouped = folds.drop(columns=["repeat", "fold"]).groupby(["penalty", "lam"])
    means = grouped.mean()
    means.insert(1, "log_loss_sd", grouped.log_loss.std(ddof=0))
    summary = pd.read_csv(ROOT / "experiments/summary.csv", index_col=["penalty", "lam"])
    pd.testing.assert_frame_equal(means, summary.sort_index(), check_exact=False, atol=1e-10)


def test_final_results_match_development_selected_model():
    X, X_test, y, y_test = dev_test_split()
    assert X.shape == (455, 30) and X_test.shape == (114, 30)
    assert y.sum() == 170 and y_test.sum() == 42
    scaler = StandardScaler().fit(X)
    X, X_test = scaler.transform(X), scaler.transform(X_test)
    summary = pd.read_csv(ROOT / "experiments/summary.csv")
    strength = summary.query("penalty == 'L1'").set_index("lam").log_loss.idxmin()
    assert strength == 0.003
    saved = pd.read_csv(ROOT / "reports/final_results.csv", index_col=0)
    for name, penalty, lam in [("Before", "none", 0), ("After", "L1", strength)]:
        model = make_model(penalty, lam, len(y)).fit(X, y)
        scores = evaluate(y_test, model.predict_proba(X_test)[:, 1])
        train = evaluate(y, model.predict_proba(X)[:, 1])
        scores["train log_loss"] = train["log_loss"]
        scores["gap (test - train)"] = scores["log_loss"] - train["log_loss"]
        scores["train accuracy"] = train["accuracy"]
        np.testing.assert_allclose(saved.loc[list(scores), name], list(scores.values()), atol=1e-6)
    np.testing.assert_allclose(saved.Change, saved.After - saved.Before)
