"""Command line: ``medmnist-bench train CONFIG`` and ``medmnist-bench report RUNS``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .config import load_config

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Reproducible ResNet baselines on MedMNIST."
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"medmnist-baselines {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Reproducible ResNet baselines on MedMNIST."""


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="YAML config, e.g. configs/dermamnist_resnet18.yaml")],
    epochs: Annotated[int | None, typer.Option(help="Override the number of epochs.")] = None,
    seed: Annotated[int | None, typer.Option(help="Override the random seed.")] = None,
    device: Annotated[str | None, typer.Option(help="auto, cuda, mps or cpu.")] = None,
    out_dir: Annotated[str | None, typer.Option(help="Where run folders go (default runs/).")] = None,
    synthetic: Annotated[
        bool, typer.Option(help="Use a tiny synthetic dataset (offline smoke test).")
    ] = False,
) -> None:
    """Train one model and write its run folder."""
    from .data import synthetic_splits
    from .train import train as run_training

    try:
        cfg = load_config(config, epochs=epochs, seed=seed, device=device, out_dir=out_dir)
    except (ValueError, FileNotFoundError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    if synthetic:
        from .data import dataset_info

        real = dataset_info(cfg.dataset)  # shapes come from the package metadata, no download
        cfg.name = f"synthetic_{cfg.run_name}"
        cfg.num_workers = 0
        splits, info = synthetic_splits(
            cfg, n_classes=real.n_classes, n_channels=3 if cfg.as_rgb else real.n_channels
        )
        run_training(cfg, splits, info, log=typer.echo, data_source="synthetic")
    else:
        run_training(cfg, log=typer.echo)


@app.command()
def report(
    runs_dir: Annotated[Path, typer.Argument(help="Folder containing run folders.")] = Path("runs"),
    out: Annotated[Path, typer.Option(help="Markdown file for the results table.")] = Path(
        "results/RESULTS.md"
    ),
    curves: Annotated[Path, typer.Option(help="Figure of validation AUC curves.")] = Path(
        "results/curves.png"
    ),
    update_readme: Annotated[
        Path | None, typer.Option(help="Also replace the results block in this README.")
    ] = None,
) -> None:
    """Build the results table (and curves figure) from finished runs."""
    from .report import collect, plot_curves, summarize, to_markdown
    from .report import update_readme as write_readme

    runs = collect(runs_dir)
    if not runs:
        typer.secho(f"No finished runs in {runs_dir}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    table = to_markdown(summarize(runs))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n")
    plot_curves(runs_dir, curves)
    if update_readme:
        figure = os.path.relpath(curves, update_readme.resolve().parent)
        write_readme(update_readme, f"{table}\n\n![Validation AUC per epoch]({Path(figure).as_posix()})")
    typer.echo(table)


if __name__ == "__main__":
    app()
