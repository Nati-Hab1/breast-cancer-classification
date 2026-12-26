"""Dataset loading and splitting.

Breast Cancer Wisconsin (Diagnostic): 569 tumours, 30 numeric features.
scikit-learn codes malignant as 0; we flip it so that 1 = malignant, which makes
recall mean "share of cancers we caught".
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42


def load_frame():
    raw = load_breast_cancer(as_frame=True)
    return raw.data, (raw.target == 0).astype(int).rename("malignant")


def dev_test_split():
    """80 % development data, 20 % test data. The test part is only used once, at the end."""
    X, y = load_frame()
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SPLIT_SEED)
    return tuple(a.to_numpy() for a in (X_dev, X_test, y_dev, y_test))
