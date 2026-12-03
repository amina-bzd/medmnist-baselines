"""Collect finished runs into a results table next to the published MedMNIST v2 numbers."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

# Test AUC / ACC from the MedMNIST v2 paper, Table 3 (Yang et al., Scientific Data 2023).
BENCHMARK = {
    ("dermamnist", "resnet18", 28): (0.917, 0.735),
    ("dermamnist", "resnet18", 224): (0.920, 0.754),
    ("dermamnist", "resnet50", 28): (0.913, 0.735),
    ("dermamnist", "resnet50", 224): (0.912, 0.731),
    ("pneumoniamnist", "resnet18", 28): (0.944, 0.854),
    ("pneumoniamnist", "resnet18", 224): (0.956, 0.864),
    ("pneumoniamnist", "resnet50", 28): (0.948, 0.854),
    ("pneumoniamnist", "resnet50", 224): (0.962, 0.884),
}
START, END = "<!-- results:start -->", "<!-- results:end -->"


def collect(runs_dir: str | Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/metrics.json"))]


def _fmt(values: list[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def summarize(runs: list[dict]) -> list[dict]:
    """One row per (dataset, model, size); mean ± SD when several seeds were run."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        source = r.get("data", "medmnist")
        groups.setdefault((r["dataset"], r["model"], r["size"], source), []).append(r)
    rows = []
    for key in sorted(groups):
        rs = groups[key]
        synthetic = key[3] == "synthetic"
        paper = BENCHMARK.get(key[:3])
        rows.append(
            {
                "dataset": f"{key[0]} (synthetic data)" if synthetic else key[0],
                "model": f"{'ResNet-18' if key[1] == 'resnet18' else 'ResNet-50'} ({key[2]})",
                "seeds": len(rs),
                "test_auc": _fmt([r["test_auc"] for r in rs]),
                "test_acc": _fmt([r["test_acc"] for r in rs]),
                "paper_auc": f"{paper[0]:.3f}" if paper else "–",
                "paper_acc": f"{paper[1]:.3f}" if paper else "–",
                "minutes": f"{statistics.mean(r['train_seconds'] for r in rs) / 60:.1f}",
                "device": rs[0]["device"],
            }
        )
    return rows


def to_markdown(rows: list[dict]) -> str:
    head = (
        "| Dataset | Model | Seeds | Test AUC | Test ACC | Paper AUC | Paper ACC | Train time (min) |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    lines = [
        f"| {r['dataset']} | {r['model']} | {r['seeds']} | **{r['test_auc']}** | **{r['test_acc']}** | "
        f"{r['paper_auc']} | {r['paper_acc']} | {r['minutes']} ({r['device']}) |"
        for r in rows
    ]
    return "\n".join([head, *lines])


def update_readme(readme: str | Path, table: str) -> None:
    """Replace the text between the results markers in the README."""
    path = Path(readme)
    text = path.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{path} has no {START} ... {END} block")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    path.write_text(f"{before}{START}\n{table}\n{END}{after}")


def plot_curves(runs_dir: str | Path, out: str | Path) -> None:
    """Validation AUC per epoch for every run, one panel per dataset."""
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def panel(m: dict) -> str:
        return m["dataset"] + (" (synthetic data)" if m.get("data") == "synthetic" else "")

    runs = sorted(Path(runs_dir).glob("*/history.csv"))
    datasets = sorted({panel(json.loads((p.parent / "metrics.json").read_text())) for p in runs})
    if not datasets:
        raise FileNotFoundError(f"No finished runs in {runs_dir}")
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.4), squeeze=False)
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
    for ax, ds in zip(axes[0], datasets, strict=True):
        i = 0
        for p in runs:
            m = json.loads((p.parent / "metrics.json").read_text())
            if panel(m) != ds:
                continue
            with p.open() as f:
                rows = list(csv.DictReader(f))
            ax.plot(
                [int(r["epoch"]) for r in rows],
                [float(r["val_auc"]) for r in rows],
                color=colors[i % len(colors)],
                lw=1.5,
                label=f"seed {m['seed']}",
            )
            i += 1
        paper = BENCHMARK.get((m["dataset"], m["model"], m["size"]))
        if paper:
            ax.axhline(paper[0], color="#666666", ls="--", lw=1, label="paper test AUC")
        ax.set_title(ds, loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation AUC")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
