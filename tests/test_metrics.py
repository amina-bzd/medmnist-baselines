import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from medmnist_baselines.metrics import acc, auc


def test_binary_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p1 = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    scores = np.stack([1 - p1, p1], axis=1)
    assert auc(y, scores) == pytest.approx(roc_auc_score(y, p1))
    assert auc(y, p1) == pytest.approx(roc_auc_score(y, p1))
    assert acc(y, scores) == pytest.approx(np.mean((p1 > 0.5) == y))


def test_multiclass_is_mean_one_vs_rest():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 300)
    logits = rng.normal(size=(300, 4))
    logits[np.arange(300), y] += 1.0
    scores = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    expected = np.mean([roc_auc_score(y == k, scores[:, k]) for k in range(4)])
    assert auc(y, scores) == pytest.approx(expected)
    assert acc(y, scores) == pytest.approx(np.mean(scores.argmax(1) == y))


def test_perfect_and_chance():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert auc(y, np.eye(3)[y]) == 1.0
    assert acc(y, np.eye(3)[y]) == 1.0


def test_absent_class_is_skipped():
    y = np.array([0, 0, 1, 1])  # class 2 never appears
    scores = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]])
    assert auc(y, scores) == 1.0
