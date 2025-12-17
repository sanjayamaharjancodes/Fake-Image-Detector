"""Training module entry point."""
from backend.training.train import train_model
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m backend.training.train <dataset_path> <signal_name> [version]")
        sys.exit(1)
    
    dataset_path = Path(sys.argv[1])
    signal_name = sys.argv[2]
    version = sys.argv[3] if len(sys.argv) > 3 else "v1.0.0"
    
    success = train_model(dataset_path, signal_name, version)
    sys.exit(0 if success else 1)

