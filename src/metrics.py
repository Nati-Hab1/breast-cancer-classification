"""Evaluation metrics. The positive class is always malignant (1)."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def log_loss_per_sample(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y, p):
    return float(log_loss_per_sample(y, p).mean())


def evaluate(y, p):
    hat = (p >= 0.5).astype(int)
    return {
        "log_loss": log_loss(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "accuracy": accuracy_score(y, hat),
        "precision": precision_score(y, hat, zero_division=0),
        "recall": recall_score(y, hat),
        "f1": f1_score(y, hat),
        "roc_auc": roc_auc_score(y, p),
    }
