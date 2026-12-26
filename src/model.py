"""Logistic regression with an optional penalty. Every experiment uses this one function."""
from sklearn.linear_model import LogisticRegression


def make_model(penalty, lam, n_rows, l1_ratio=0.5):
    """Minimizes: mean log loss + lam * penalty.

    penalty: "none", "L1" = sum(|w|), "L2" = sum(w^2), or "Elastic Net" = a mix of both,
    where l1_ratio is the share of L1. The intercept is never penalized.

    scikit-learn adds alpha * sum(|w|) and alpha/2 * sum(w^2) to the *sum* of the errors,
    so lam is converted here.
    """
    if penalty == "none":
        return LogisticRegression(alpha=0, solver="lbfgs", max_iter=5000)
    if penalty == "L2":
        return LogisticRegression(alpha=2 * lam * n_rows, l1_ratio=0, solver="lbfgs", max_iter=5000)
    if penalty == "L1":
        return LogisticRegression(alpha=lam * n_rows, l1_ratio=1, solver="newton-cd", max_iter=5000)
    if penalty == "Elastic Net":
        a, b = lam * l1_ratio * n_rows, 2 * lam * (1 - l1_ratio) * n_rows
        return LogisticRegression(alpha=a + b, l1_ratio=a / (a + b), solver="saga", random_state=42, tol=1e-5, max_iter=50_000)
    raise ValueError(f"unknown penalty: {penalty}")
