"""Compare logistic regression without a penalty, with L1, L2 and Elastic Net.

    python experiments/run_experiments.py

3 x 5-fold cross-validation on the development data (80 %). Every setting sees the same
15 splits. Writes folds.csv, summary.csv and result.png into this folder.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src import plotting as pl
from src.data import dev_test_split
from src.metrics import evaluate, log_loss
from src.model import make_model

FOLDS, REPEATS = 5, 3
STRENGTHS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
SETTINGS = [("none", 0.0)] + [(p, lam) for p in ("L1", "L2", "Elastic Net") for lam in STRENGTHS]


def run_split(X, y, repeat, fold, train, val):
    scaler = StandardScaler().fit(X[train])              # fitted on the training fold only
    X_train, X_val = scaler.transform(X[train]), scaler.transform(X[val])
    rows = []
    for penalty, lam in SETTINGS:
        model = make_model(penalty, lam, len(train)).fit(X_train, y[train])
        row = {"penalty": penalty, "lam": lam, "repeat": repeat, "fold": fold}
        row |= evaluate(y[val], model.predict_proba(X_val)[:, 1])
        row["train_log_loss"] = log_loss(y[train], model.predict_proba(X_train)[:, 1])
        row["gap"] = row["log_loss"] - row["train_log_loss"]
        row["features_used"] = int((model.coef_ != 0).sum())
        row["mean_abs_weight"] = float(abs(model.coef_).mean())
        rows.append(row)
    return rows


def main():
    X, _, y, _ = dev_test_split()
    parts = Parallel(n_jobs=4)(
        delayed(run_split)(X, y, repeat, fold, train, val)
        for repeat in range(REPEATS)
        for fold, (train, val) in enumerate(
            StratifiedKFold(FOLDS, shuffle=True, random_state=repeat).split(X, y)
        )
    )
    folds = pd.DataFrame([row for part in parts for row in part])
    folds.to_csv(HERE / "folds.csv", index=False)
    grouped = folds.drop(columns=["repeat", "fold"]).groupby(["penalty", "lam"], sort=False)
    summary = grouped.mean()
    summary.insert(1, "log_loss_sd", grouped.log_loss.std(ddof=0))
    summary.to_csv(HERE / "summary.csv")

    best = summary.loc[summary.groupby("penalty", sort=False).log_loss.idxmin()].reset_index()
    pl.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    names = [p if p != "none" else "No penalty" for p in best.penalty]
    ax.bar_label(ax.barh(names, best.log_loss, color=best.penalty.map(pl.PENALTIES), height=0.6), fmt="%.3f", padding=4)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.margins(x=0.14)
    ax.set(title="Best setting of each penalty", xlabel="Validation log loss")
    for penalty in ("L1", "L2", "Elastic Net"):
        s = summary.loc[penalty]
        axes[1].plot(s.index, s.log_loss, "o-", color=pl.PENALTIES[penalty], label=penalty)
        axes[2].plot(s.index, s.features_used, "o-", color=pl.PENALTIES[penalty], label=penalty)
    axes[1].set(xscale="log", title="Strength of the penalty", xlabel="λ (stronger to the right)", ylabel="Validation log loss")
    axes[1].set_ylim(bottom=0)
    axes[2].set(xscale="log", title="Features still in use", xlabel="λ (stronger to the right)", ylabel="Features (of 30)", ylim=(0, 32))
    axes[1].legend(); axes[2].legend()
    fig.savefig(HERE / "result.png")
    print(summary[["log_loss", "train_log_loss", "gap", "accuracy", "recall", "roc_auc", "features_used", "mean_abs_weight"]].round(4).to_string())
    wide = folds.merge(best[["penalty", "lam"]]).pivot_table(index=["repeat", "fold"], columns="penalty", values="log_loss")
    print("Splits won by L1 (of 15):", {p: int((wide.L1 < wide[p]).sum()) for p in wide if p != "L1"})


if __name__ == "__main__":
    main()
