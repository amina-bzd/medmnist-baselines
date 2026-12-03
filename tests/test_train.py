import csv
import json
from pathlib import Path

import pytest

from medmnist_baselines.train import resolve_device, train


def test_writes_all_outputs(tiny_cfg, tiny_data):
    splits, info = tiny_data
    metrics = train(tiny_cfg, splits, info, log=lambda _: None)
    run = Path(tiny_cfg.out_dir) / "tiny"
    for f in ("config.yaml", "history.csv", "best.pt", "metrics.json", "curves.png"):
        assert (run / f).exists(), f
    saved = json.loads((run / "metrics.json").read_text())
    assert saved == metrics
    assert 1 <= metrics["best_epoch"] <= 2
    assert 0.0 <= metrics["test_auc"] <= 1.0 and 0.0 <= metrics["test_acc"] <= 1.0
    rows = list(csv.DictReader((run / "history.csv").open()))
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert float(rows[1]["lr"]) == pytest.approx(1e-4)  # decayed after milestone 1


def test_same_seed_same_result(tiny_cfg, tiny_data, tmp_path):
    splits, info = tiny_data
    a = train(tiny_cfg, splits, info, log=lambda _: None)
    tiny_cfg.out_dir = str(tmp_path / "again")
    b = train(tiny_cfg, splits, info, log=lambda _: None)
    assert a["test_auc"] == pytest.approx(b["test_auc"], abs=1e-6)
    assert a["val_auc"] == pytest.approx(b["val_auc"], abs=1e-6)


def test_learns_the_synthetic_task(tiny_cfg, tmp_path):
    from medmnist_baselines.data import synthetic_splits

    tiny_cfg.epochs, tiny_cfg.milestones = 5, [4]
    splits, info = synthetic_splits(tiny_cfg, n_classes=2, n_channels=1, n=128)
    metrics = train(tiny_cfg, splits, info, log=lambda _: None)
    assert metrics["val_auc"] > 0.8


def test_resolve_device():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda", "mps")
