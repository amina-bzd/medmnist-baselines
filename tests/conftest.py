import pytest

from medmnist_baselines.config import Config
from medmnist_baselines.data import synthetic_splits


@pytest.fixture
def tiny_cfg(tmp_path) -> Config:
    """Two quick epochs on CPU with a small batch, writing into a temporary folder."""
    return Config(
        epochs=2,
        batch_size=32,
        milestones=[1],
        num_workers=0,
        device="cpu",
        out_dir=str(tmp_path / "runs"),
        name="tiny",
    )


@pytest.fixture
def tiny_data(tiny_cfg):
    return synthetic_splits(tiny_cfg, n_classes=3, n_channels=1, n=64)
