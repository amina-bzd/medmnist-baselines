import pytest

from medmnist_baselines.config import Config, load_config, save_config


def test_defaults_follow_the_paper():
    cfg = Config()
    assert (cfg.epochs, cfg.batch_size, cfg.lr, cfg.milestones, cfg.gamma) == (100, 128, 0.001, [50, 75], 0.1)
    assert cfg.augment is False
    assert cfg.run_name == "dermamnist_resnet18_28_seed0"


def test_shipped_configs_load():
    for name in ("dermamnist", "pneumoniamnist"):
        cfg = load_config(f"configs/{name}_resnet18.yaml")
        assert cfg.dataset == name and cfg.model == "resnet18" and cfg.size == 28


def test_overrides_and_none(tmp_path):
    cfg = load_config("configs/dermamnist_resnet18.yaml", epochs=3, seed=None)
    assert cfg.epochs == 3 and cfg.seed == 0


def test_round_trip(tmp_path):
    cfg = Config(dataset="pneumoniamnist", seed=4)
    save_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == cfg


@pytest.mark.parametrize(
    "bad", [{"size": 32}, {"model": "vgg16"}, {"epochs": 0}, {"lr": 0}, {"batch_size": -1}]
)
def test_validation(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_unknown_key(tmp_path):
    (tmp_path / "c.yaml").write_text("dataset: dermamnist\nlearning_rate: 0.1\n")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(tmp_path / "c.yaml")
