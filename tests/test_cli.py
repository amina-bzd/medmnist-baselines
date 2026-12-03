from typer.testing import CliRunner

from medmnist_baselines.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and "0.1.0" in result.output


def test_train_synthetic_then_report(tmp_path):
    runs = tmp_path / "runs"
    for cfg in ("configs/dermamnist_resnet18.yaml", "configs/pneumoniamnist_resnet18.yaml"):
        result = runner.invoke(
            app, ["train", cfg, "--synthetic", "--epochs", "2", "--device", "cpu", "--out-dir", str(runs)]
        )
        assert result.exit_code == 0, result.output
        assert "test AUC" in result.output
    assert (runs / "synthetic_dermamnist_resnet18_28_seed0" / "metrics.json").exists()
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->\n<!-- results:end -->\n")
    result = runner.invoke(
        app,
        [
            "report",
            str(runs),
            "--out",
            str(tmp_path / "RESULTS.md"),
            "--curves",
            str(tmp_path / "curves.png"),
            "--update-readme",
            str(readme),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "dermamnist" in (tmp_path / "RESULTS.md").read_text()
    assert "pneumoniamnist" in readme.read_text()
    assert (tmp_path / "curves.png").stat().st_size > 10_000


def test_bad_config(tmp_path):
    (tmp_path / "c.yaml").write_text("size: 30\n")
    result = runner.invoke(app, ["train", str(tmp_path / "c.yaml"), "--synthetic"])
    assert result.exit_code == 2


def test_report_without_runs(tmp_path):
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 1
