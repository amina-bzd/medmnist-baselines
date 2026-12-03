"""Experiment configuration, loaded from a YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

SUPPORTED_TASKS = ("multi-class", "binary-class", "ordinal-regression")
SIZES = (28, 64, 128, 224)


@dataclass
class Config:
    """Defaults follow the MedMNIST v2 paper's ResNet baseline."""

    dataset: str = "dermamnist"  # any 2D MedMNIST flag with a single-label task
    size: int = 28  # image size; 28 is the original MedMNIST
    as_rgb: bool = False  # repeat grey channels to 3
    model: str = "resnet18"
    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.001
    milestones: list[int] = field(default_factory=lambda: [50, 75])  # lr x 0.1 at these epochs
    gamma: float = 0.1
    weight_decay: float = 0.0
    augment: bool = False  # the paper uses no augmentation
    seed: int = 0
    num_workers: int = 2
    device: str = "auto"  # auto, cuda, mps or cpu
    data_dir: str = "data"
    out_dir: str = "runs"
    name: str | None = None  # run folder name; default <dataset>_<model>_<size>_seed<seed>

    def __post_init__(self) -> None:
        if self.size not in SIZES:
            raise ValueError(f"size must be one of {SIZES}")
        if self.model not in ("resnet18", "resnet50"):
            raise ValueError("model must be resnet18 or resnet50")
        if self.epochs < 1 or self.batch_size < 1 or self.lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive")

    @property
    def run_name(self) -> str:
        return self.name or f"{self.dataset}_{self.model}_{self.size}_seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Read a YAML file and apply keyword overrides (``None`` values are ignored)."""
    data: dict = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name for f in fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Config(**data)


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
