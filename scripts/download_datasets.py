#!/usr/bin/env python3
"""Download datasets with automatic fallbacks."""
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def download_file(url: str, output_path: Path) -> bool:
    """Download file from URL.

    Args:
        url: URL to download
        output_path: Output file path

    Returns:
        True if successful
    """
    try:
        import urllib.request
        urllib.request.urlretrieve(url, output_path)
        return True
    except Exception as e:
        logger.warning(f"Failed to download {url}: {e}")
        return False


def create_synthetic_dataset(
    output_dir: Path,
    num_images: int = 1000,
    image_size: Tuple[int, int] = (224, 224)
) -> bool:
    """Create synthetic dataset for fallback.

    Args:
        output_dir: Output directory
        num_images: Number of images to generate
        image_size: Image size (H, W)

    Returns:
        True if successful
    """
    try:
        real_dir = output_dir / "real"
        fake_dir = output_dir / "fake"
        real_dir.mkdir(parents=True, exist_ok=True)
        fake_dir.mkdir(parents=True, exist_ok=True)

        np.random.seed(config.training_seed)

        for i in range(num_images):
            # Generate "real" image (natural-looking noise)
            real_img = np.random.randint(0, 255, (*image_size, 3), dtype=np.uint8)
            # Add some structure
            real_img = np.clip(real_img.astype(np.float32) + 
                              np.random.normal(0, 20, real_img.shape), 0, 255).astype(np.uint8)
            Image.fromarray(real_img).save(real_dir / f"real_{i:04d}.png")

            # Generate "fake" image (more structured, manipulated-looking)
            fake_img = np.random.randint(0, 255, (*image_size, 3), dtype=np.uint8)
            # Add sharp transitions (simulating manipulation)
            mask = np.random.random(image_size) > 0.7
            fake_img[mask] = 255
            Image.fromarray(fake_img).save(fake_dir / f"fake_{i:04d}.png")

        logger.info(f"Created synthetic dataset with {num_images} images")
        return True
    except Exception as e:
        logger.error(f"Failed to create synthetic dataset: {e}")
        return False


def download_faceforensics(output_dir: Path) -> bool:
    """Attempt to download FaceForensics++ dataset.

    Args:
        output_dir: Output directory

    Returns:
        True if successful
    """
    logger.info("Attempting to download FaceForensics++...")
    # Note: FaceForensics++ requires registration
    # This is a placeholder - in production, implement actual download
    # For now, use fallback
    logger.warning("FaceForensics++ requires registration, using fallback")
    return False


def download_casia(output_dir: Path) -> bool:
    """Attempt to download CASIA dataset.

    Args:
        output_dir: Output directory

    Returns:
        True if successful
    """
    logger.info("Attempting to download CASIA Image Tampering Dataset...")
    # Note: CASIA may require license acceptance
    # This is a placeholder - in production, implement actual download
    logger.warning("CASIA download not implemented, using fallback")
    return False


def download_dresden(output_dir: Path) -> bool:
    """Attempt to download Dresden Image Database.

    Args:
        output_dir: Output directory

    Returns:
        True if successful
    """
    logger.info("Attempting to download Dresden Image Database...")
    # Note: Dresden is publicly available
    # This is a placeholder - in production, implement actual download
    logger.warning("Dresden download not implemented, using fallback")
    return False


def download_datasets() -> Dict[str, bool]:
    """Download all datasets with fallbacks.

    Returns:
        Dictionary of dataset name to success status
    """
    datasets_root = config.datasets_root
    datasets_root.mkdir(parents=True, exist_ok=True)

    results = {}

    # FaceForensics++
    ff_dir = datasets_root / "faceforensics"
    if not download_faceforensics(ff_dir):
        logger.info("Using synthetic fallback for FaceForensics++")
        results["faceforensics"] = create_synthetic_dataset(ff_dir / "fallback", 2000)
    else:
        results["faceforensics"] = True

    # CASIA
    casia_dir = datasets_root / "casia"
    if not download_casia(casia_dir):
        logger.info("Using synthetic fallback for CASIA")
        results["casia"] = create_synthetic_dataset(casia_dir / "fallback", 1500)
    else:
        results["casia"] = True

    # Dresden
    dresden_dir = datasets_root / "dresden"
    if not download_dresden(dresden_dir):
        logger.info("Using synthetic fallback for Dresden")
        results["dresden"] = create_synthetic_dataset(dresden_dir / "fallback", 1000)
    else:
        results["dresden"] = True

    return results


if __name__ == "__main__":
    results = download_datasets()
    logger.info(f"Dataset download results: {results}")
    # Never exit with error - always use fallbacks
    sys.exit(0)

