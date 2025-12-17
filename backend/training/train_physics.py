"""Physics signal training."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.training.train import train_model

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-version", default="v1.0.0")
    args = parser.parse_args()
    
    success = train_model(args.dataset, "physics", args.output_version)
    
    # If training fails, mark as analytical-only
    if not success:
        from backend.core_engine.registry import ModelRegistry
        registry = ModelRegistry()
        model_dir = registry.get_model_dir("physics", args.output_version)
        model_dir.mkdir(parents=True, exist_ok=True)
        import json
        with open(model_dir / "analytical_only.json", "w") as f:
            json.dump({"analytical_only": True}, f)
        print("Physics training failed, marked as analytical-only")

