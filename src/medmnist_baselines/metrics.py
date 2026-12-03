"""AUC and ACC, computed the way the MedMNIST benchmark reports them."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Binary: AUC of the positive-class score. Multi-class: mean one-vs-rest AUC over classes."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score)
    if y_score.ndim == 1 or y_score.shape[1] == 1:
        return float(roc_auc_score(y_true, y_score.ravel()))
    if y_score.shape[1] == 2:
        return float(roc_auc_score(y_true, y_score[:, 1]))
    per_class = []
    for c in range(y_score.shape[1]):
        positives = y_true == c
        if positives.all() or not positives.any():
            continue  # AUC is undefined for a class absent from (or filling) the split
        per_class.append(roc_auc_score(positives, y_score[:, c]))
    return float(np.mean(per_class))


def acc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Accuracy of the arg-max prediction (threshold 0.5 for a single binary score)."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score)
    pred = (y_score.ravel() > 0.5).astype(int) if y_score.ndim == 1 else y_score.argmax(axis=1)
    return float((pred == y_true).mean())
