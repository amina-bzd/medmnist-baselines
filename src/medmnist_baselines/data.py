"""MedMNIST data loading, plus a synthetic stand-in for tests and dry runs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import SUPPORTED_TASKS, Config


@dataclass
class DataInfo:
    task: str
    n_channels: int
    n_classes: int
    class_names: list[str]


def dataset_info(flag: str) -> DataInfo:
    from medmnist import INFO

    if flag not in INFO:
        raise ValueError(f"Unknown MedMNIST dataset {flag!r}. Options: {sorted(INFO)}")
    info = INFO[flag]
    if info["task"] not in SUPPORTED_TASKS:
        raise ValueError(f"{flag} is a {info['task']} task; only {SUPPORTED_TASKS} are supported")
    if "3d" in flag:
        raise ValueError("3D datasets are not supported by this repo")
    labels = [info["label"][k] for k in sorted(info["label"], key=int)]
    return DataInfo(info["task"], info["n_channels"], len(labels), labels)


def build_transforms(cfg: Config, train: bool) -> transforms.Compose:
    steps: list = []
    if train and cfg.augment:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    steps += [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
    return transforms.Compose(steps)


class _LabelSqueeze(Dataset):
    """MedMNIST labels come as shape (1,): return a plain integer instead."""

    def __init__(self, ds: Dataset, as_rgb: bool):
        self.ds, self.as_rgb = ds, as_rgb

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        if self.as_rgb and x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        return x, int(np.asarray(y).ravel()[0])


def medmnist_splits(cfg: Config) -> tuple[dict[str, Dataset], DataInfo]:
    """Train / val / test datasets for ``cfg.dataset`` (downloaded on first use)."""
    import medmnist
    from medmnist import INFO

    info = dataset_info(cfg.dataset)
    cls = getattr(medmnist, INFO[cfg.dataset]["python_class"])
    root = _ensure_dir(cfg.data_dir)
    splits = {}
    for split in ("train", "val", "test"):
        ds = cls(
            split=split,
            transform=build_transforms(cfg, split == "train"),
            download=True,
            root=root,
            size=cfg.size,
        )
        splits[split] = _LabelSqueeze(ds, cfg.as_rgb)
    return splits, info


class SyntheticMedMNIST(Dataset):
    """Random images whose mean brightness depends on the class: learnable, tiny, offline."""

    def __init__(self, n: int, n_classes: int, n_channels: int, size: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, n_classes, (n,), generator=g)
        noise = torch.randn(n, n_channels, size, size, generator=g)
        self.x = noise * 0.5 + (self.y.float() / max(n_classes - 1, 1) - 0.5).view(-1, 1, 1, 1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def synthetic_splits(cfg: Config, n_classes: int = 7, n_channels: int = 3, n: int = 96):
    info = DataInfo("multi-class", n_channels, n_classes, [f"class {i}" for i in range(n_classes)])
    sizes = {"train": n, "val": n // 2, "test": n // 2}
    splits = {
        k: SyntheticMedMNIST(v, n_classes, n_channels, cfg.size, cfg.seed + i)
        for i, (k, v) in enumerate(sizes.items())
    }
    return splits, info


def loaders(splits: dict[str, Dataset], cfg: Config, seed: int) -> dict[str, DataLoader]:
    g = torch.Generator().manual_seed(seed)
    return {
        name: DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(name == "train"),
            generator=g,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for name, ds in splits.items()
    }


def _ensure_dir(path: str) -> str:
    from pathlib import Path

    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)
