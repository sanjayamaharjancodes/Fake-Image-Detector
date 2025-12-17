"""CLI tool for registry management."""
import sys
from pathlib import Path

import typer

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.core_engine.registry import ModelRegistry
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)
app = typer.Typer()
registry = ModelRegistry()


@app.command()
def promote(signal: str, version: str):
    """Promote a model version to active."""
    try:
        registry.promote_version(signal, version)
        typer.echo(f"Promoted {signal} to version {version}")
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def rollback(signal: str, version: str):
    """Rollback to a previous version."""
    try:
        registry.rollback_version(signal, version)
        typer.echo(f"Rolled back {signal} to version {version}")
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def list_models(signal: str = None):
    """List all models or models for a specific signal."""
    if signal:
        versions = registry.list_versions(signal)
        active = registry.get_active_version(signal)
        typer.echo(f"Signal: {signal}")
        typer.echo(f"Active version: {active}")
        typer.echo(f"Available versions: {', '.join(versions)}")
    else:
        signals = ["noise", "frequency", "resampling", "physics"]
        for sig in signals:
            versions = registry.list_versions(sig)
            active = registry.get_active_version(sig)
            typer.echo(f"{sig}: active={active}, versions={versions}")


@app.command()
def verify_registry():
    """Verify registry integrity."""
    signals = ["noise", "frequency", "resampling", "physics"]
    all_valid = True

    for signal in signals:
        version = registry.get_active_version(signal)
        if not version:
            typer.echo(f"❌ {signal}: No active version", err=True)
            all_valid = False
            continue

        model_path = registry.get_model_path(signal, version)
        if not model_path.exists():
            typer.echo(f"❌ {signal}: Model file missing", err=True)
            all_valid = False
            continue

        expected_hash = registry.get_sha256_hash(signal, version)
        if expected_hash:
            if not registry.verify_sha256(model_path, expected_hash):
                typer.echo(f"❌ {signal}: SHA256 mismatch", err=True)
                all_valid = False
                continue

        typer.echo(f"✅ {signal}: {version}")

    if all_valid:
        typer.echo("Registry verification passed")
    else:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

