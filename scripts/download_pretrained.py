#!/usr/bin/env python3
"""Download pretrained models with fallbacks."""
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def download_noiseprint() -> bool:
    """Attempt to download NoisePrint model.

    Returns:
        True if successful
    """
    logger.info("Attempting to download NoisePrint model...")
    # Note: In production, implement actual download from GitHub
    # For now, return False to trigger training
    logger.warning("NoisePrint download not implemented, will train from dataset")
    return False


def download_pretrained_models() -> dict:
    """Download all pretrained models.

    Returns:
        Dictionary of model name to success status
    """
    results = {
        "noiseprint": download_noiseprint(),
        # Add other pretrained models here
    }
    
    return results


if __name__ == "__main__":
    results = download_pretrained_models()
    logger.info(f"Pretrained model download results: {results}")
    # Never exit with error - training will proceed
    sys.exit(0)

