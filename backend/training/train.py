"""Main training script."""
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.core_engine.registry import ModelRegistry
from backend.shared.config import config
from backend.shared.logging import setup_logging
from backend.training.calibration import calibrate_model, save_calibration
from backend.training.dataset_loader import create_data_loaders
from backend.training.model_builder import SimpleCNN, export_to_onnx

logger = setup_logging(__name__)


def train_model(
    dataset_root: Path,
    signal_name: str,
    output_version: str = "v1.0.0",
    epochs: int = 10
) -> bool:
    """Train a model for a signal.

    Args:
        dataset_root: Dataset root directory
        signal_name: Signal name
        output_version: Output version
        epochs: Number of training epochs

    Returns:
        True if successful
    """
    try:
        logger.info(f"Training {signal_name} model...")

        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset_root,
            batch_size=config.training_batch_size,
            seed=config.training_seed
        )

        # Create model
        model = SimpleCNN(num_classes=1, input_channels=3)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        # Loss and optimizer
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=config.training_learning_rate)

        # Training loop
        best_val_loss = float('inf')
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for images, labels in train_loader:
                images = images.to(device).float()
                labels = labels.to(device).float().unsqueeze(1)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            # Validation
            model.eval()
            val_loss = 0.0
            val_scores = []
            val_labels = []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device).float()
                    labels = labels.to(device).float().unsqueeze(1)

                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

                    # Collect scores for calibration
                    scores = torch.sigmoid(outputs).cpu().numpy() * 100.0
                    val_scores.extend(scores.flatten())
                    val_labels.extend(labels.cpu().numpy().flatten())

            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            logger.info(
                f"Epoch {epoch+1}/{epochs}: "
                f"train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}"
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
        # Save best model
        registry = ModelRegistry()
        model_dir = registry.get_model_dir(signal_name, output_version)
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_dir / "model.pth")

        # Calibration
        val_scores = np.array(val_scores)
        val_labels = np.array(val_labels)
        calibration = calibrate_model(val_scores, val_labels, method="platt")
        save_calibration(calibration, model_dir / "calibration.json")

        # Try to export to ONNX (but don't fail if it doesn't work)
        onnx_exported = False
        try:
            model.load_state_dict(torch.load(model_dir / "model.pth", map_location=device))
            model.eval()
            export_to_onnx(model, model_dir / "model.onnx")
            onnx_exported = True
            
            # Generate SHA256 for ONNX
            with open(model_dir / "model.onnx", "rb") as f:
                sha256 = hashlib.sha256(f.read()).hexdigest()
            with open(model_dir / "sha256.txt", "w") as f:
                f.write(sha256)
            logger.info(f"ONNX export successful for {signal_name}")
        except Exception as onnx_error:
            logger.warning(f"ONNX export failed for {signal_name}: {onnx_error}")
            logger.info(f"PyTorch model saved, will use PyTorch inference")
            # Generate SHA256 for PyTorch model instead
            with open(model_dir / "model.pth", "rb") as f:
                sha256 = hashlib.sha256(f.read()).hexdigest()
            with open(model_dir / "sha256.txt", "w") as f:
                f.write(sha256)

        # Save preprocessing config
        preprocessing = {
            "input_size": [224, 224],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "normalize": True
        }
        with open(model_dir / "preprocessing.yaml", "w") as f:
            yaml.dump(preprocessing, f)

        # Save metrics
        metrics = {
            "best_val_loss": float(best_val_loss),
            "epochs": epochs,
            "onnx_exported": onnx_exported
        }
        with open(model_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        # Save training metadata
        training_meta = {
            "backbone_frozen": False,
            "base_model": None,
            "model_format": "onnx" if onnx_exported else "pytorch"
        }
        with open(model_dir / "training.json", "w") as f:
            json.dump(training_meta, f, indent=2)

        logger.info(f"Successfully trained {signal_name} model (format: {'onnx' if onnx_exported else 'pytorch'})")
        return True

    except Exception as e:
        logger.error(f"Training failed for {signal_name}: {e}")
        return False

