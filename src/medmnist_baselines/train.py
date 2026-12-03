"""Training loop: Adam, step learning-rate decay, model selection on validation AUC."""

from __future__ import annotations

import csv
import json
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import Config, save_config
from .data import DataInfo, loaders, medmnist_splits
from .metrics import acc, auc
from .model import build_model, count_parameters


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total, scores, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item()
        scores.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    s, y_true = np.concatenate(scores), np.concatenate(labels)
    return {"loss": total / len(y_true), "auc": auc(y_true, s), "acc": acc(y_true, s)}


def train(
    cfg: Config,
    splits: dict | None = None,
    info: DataInfo | None = None,
    log: Callable[[str], None] = print,
    data_source: str = "medmnist",
) -> dict:
    """Train, keep the epoch with the best validation AUC, and evaluate it on the test set.

    Writes config.yaml, history.csv, best.pt, metrics.json and curves.png to
    ``<out_dir>/<run_name>/`` and returns the metrics dictionary.
    """
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if splits is None:
        splits, info = medmnist_splits(cfg)
    assert info is not None
    dl = loaders(splits, cfg, cfg.seed)

    in_channels = 3 if cfg.as_rgb else info.n_channels
    model = build_model(cfg.model, in_channels, info.n_classes, cfg.size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.milestones, gamma=cfg.gamma)
    criterion = nn.CrossEntropyLoss()

    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    log(
        f"{cfg.run_name}: {count_parameters(model) / 1e6:.1f}M parameters on {device}, "
        f"{len(splits['train'])} train / {len(splits['val'])} val / {len(splits['test'])} test"
    )

    history, best_auc, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y in dl["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            seen += len(y)
        val = evaluate(model, dl["val"], device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / seen,
                "val_loss": val["loss"],
                "val_auc": val["auc"],
                "val_acc": val["acc"],
                "lr": lr,
            }
        )
        if val["auc"] > best_auc:
            best_auc, best_epoch = val["auc"], epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        log(
            f"epoch {epoch:3d}/{cfg.epochs}  loss {running / seen:.4f}  "
            f"val AUC {val['auc']:.3f}  ACC {val['acc']:.3f}  lr {lr:.0e}"
        )
    elapsed = time.time() - start

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    val, test = evaluate(model, dl["val"], device), evaluate(model, dl["test"], device)
    metrics = {
        "dataset": cfg.dataset,
        "data": data_source,
        "model": cfg.model,
        "size": cfg.size,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "best_epoch": best_epoch,
        "val_auc": val["auc"],
        "val_acc": val["acc"],
        "test_auc": test["auc"],
        "test_acc": test["acc"],
        "parameters": count_parameters(model),
        "device": str(device),
        "train_seconds": round(elapsed, 1),
        "n_train": len(splits["train"]),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _write_history(history, run_dir / "history.csv")
    _plot_history(history, best_epoch, run_dir / "curves.png", cfg.run_name)
    log(f"best epoch {best_epoch}: test AUC {test['auc']:.3f}  ACC {test['acc']:.3f}  -> {run_dir}")
    return metrics


def _write_history(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _plot_history(rows: list[dict], best_epoch: int, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.plot(ep, [r["train_loss"] for r in rows], color="#f47230", label="train")
    a.plot(ep, [r["val_loss"] for r in rows], color="#257de0", label="val")
    a.set_title("loss", loc="left")
    a.legend(frameon=False)
    b.plot(ep, [r["val_auc"] for r in rows], color="#257de0")
    b.axvline(best_epoch, color="#666666", ls="--", lw=1)
    b.set_title(f"validation AUC (best epoch {best_epoch})", loc="left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("epoch")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
