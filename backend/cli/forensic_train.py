"""CLI tool for training."""
import sys
from pathlib import Path

import typer

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.shared.logging import setup_logging
from backend.training.train import train_model

logger = setup_logging(__name__)
app = typer.Typer()


@app.command()
def train(
    mode: str = typer.Option("full", help="Training mode: full, finetune, calibration"),
    dataset: Path = typer.Option(..., help="Dataset path"),
    signal: str = typer.Option(..., help="Signal name"),
    base_version: str = typer.Option(None, help="Base model version for finetuning"),
    output_version: str = typer.Option("v1.0.0", help="Output version")
):
    """Train a model."""
    if not dataset.exists():
        typer.echo(f"Error: Dataset path does not exist: {dataset}", err=True)
        raise typer.Exit(1)

    success = train_model(dataset, signal, output_version)
    if success:
        typer.echo(f"Successfully trained {signal} model")
    else:
        typer.echo(f"Training failed for {signal}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

