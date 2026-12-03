import json

import pytest

from medmnist_baselines.report import BENCHMARK, collect, summarize, to_markdown, update_readme


def _fake_run(root, dataset, seed, auc, acc):
    d = root / f"{dataset}_resnet18_28_seed{seed}"
    d.mkdir(parents=True)
    m = {
        "dataset": dataset,
        "model": "resnet18",
        "size": 28,
        "seed": seed,
        "test_auc": auc,
        "test_acc": acc,
        "train_seconds": 600.0,
        "device": "cuda",
    }
    (d / "metrics.json").write_text(json.dumps(m))
    (d / "history.csv").write_text("epoch,train_loss,val_loss,val_auc,val_acc,lr\n1,1.0,1.0,0.8,0.7,0.001\n")


def test_paper_numbers():
    assert BENCHMARK[("dermamnist", "resnet18", 28)] == (0.917, 0.735)
    assert BENCHMARK[("pneumoniamnist", "resnet18", 28)] == (0.944, 0.854)


def test_summary_mean_and_sd(tmp_path):
    _fake_run(tmp_path, "dermamnist", 0, 0.91, 0.73)
    _fake_run(tmp_path, "dermamnist", 1, 0.93, 0.75)
    _fake_run(tmp_path, "pneumoniamnist", 0, 0.95, 0.86)
    rows = summarize(collect(tmp_path))
    assert [r["dataset"] for r in rows] == ["dermamnist", "pneumoniamnist"]
    assert rows[0]["seeds"] == 2 and rows[0]["test_auc"] == "0.920 ± 0.014"
    assert rows[1]["test_auc"] == "0.950" and rows[1]["paper_auc"] == "0.944"
    table = to_markdown(rows)
    assert table.count("\n") == 3 and "ResNet-18 (28)" in table


def test_synthetic_runs_are_labelled(tmp_path):
    _fake_run(tmp_path, "dermamnist", 0, 0.91, 0.73)
    m = tmp_path / "dermamnist_resnet18_28_seed0" / "metrics.json"
    m.write_text(json.dumps({**json.loads(m.read_text()), "data": "synthetic"}))
    _fake_run(tmp_path, "dermamnist", 1, 0.93, 0.75)
    rows = summarize(collect(tmp_path))
    assert [r["dataset"] for r in rows] == ["dermamnist", "dermamnist (synthetic data)"]
    assert rows[0]["seeds"] == 1


def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# t\n<!-- results:start -->\nold\n<!-- results:end -->\nafter\n")
    update_readme(readme, "| new |")
    assert readme.read_text() == "# t\n<!-- results:start -->\n| new |\n<!-- results:end -->\nafter\n"


def test_update_readme_needs_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers\n")
    with pytest.raises(ValueError):
        update_readme(readme, "x")
