"""Resampling signal training."""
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
    
    train_model(args.dataset, "resampling", args.output_version)

