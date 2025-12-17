#!/usr/bin/env python3
"""Train models for all signals."""
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.core_engine.registry import ModelRegistry
from backend.shared.config import config
from backend.shared.logging import setup_logging
from backend.training.train import train_model

logger = setup_logging(__name__)


def train_all_models() -> dict:
    """Train models for all signals.

    Returns:
        Dictionary of signal name to success status
    """
    registry = ModelRegistry()
    results = {}

    signals = ["noise", "frequency", "resampling", "physics"]
    dataset_mapping = {
        "noise": "/opt/forensic-datasets/dresden/fallback",
        "frequency": "/opt/forensic-datasets/casia/fallback",
        "resampling": "/opt/forensic-datasets/faceforensics/fallback",
        "physics": "/opt/forensic-datasets/faceforensics/fallback",
    }

    for signal in signals:
        dataset_path = Path(dataset_mapping[signal])
        
        if not dataset_path.exists():
            logger.warning(f"Dataset not found for {signal}: {dataset_path}")
            # Mark as analytical-only
            model_dir = registry.get_model_dir(signal, "v1.0.0")
            model_dir.mkdir(parents=True, exist_ok=True)
            import json
            with open(model_dir / "analytical_only.json", "w") as f:
                json.dump({"analytical_only": True}, f)
            results[signal] = False
            continue

        logger.info(f"Training {signal} model from {dataset_path}")
        try:
            success = train_model(dataset_path, signal, "v1.0.0", epochs=5)
            results[signal] = success
            
            if success:
                # Create symlink
                signal_dir = registry.registry_root / "image" / signal
                active_link = signal_dir / "active"
                if active_link.exists():
                    active_link.unlink()
                active_link.symlink_to("v1.0.0")
            else:
                # Mark as analytical-only if training failed
                model_dir = registry.get_model_dir(signal, "v1.0.0")
                model_dir.mkdir(parents=True, exist_ok=True)
                import json
                with open(model_dir / "analytical_only.json", "w") as f:
                    json.dump({"analytical_only": True}, f)
        except Exception as e:
            logger.error(f"Training {signal} failed: {e}")
            results[signal] = False
            # Mark as analytical-only
            model_dir = registry.get_model_dir(signal, "v1.0.0")
            model_dir.mkdir(parents=True, exist_ok=True)
            import json
            with open(model_dir / "analytical_only.json", "w") as f:
                json.dump({"analytical_only": True}, f)

    return results


if __name__ == "__main__":
    results = train_all_models()
    logger.info(f"Training results: {results}")
    
    # Count successes
    success_count = sum(1 for v in results.values() if v)
    logger.info(f"Successfully trained {success_count}/{len(results)} models")
    
    # Never exit with error - analytical fallback will work
    sys.exit(0)

