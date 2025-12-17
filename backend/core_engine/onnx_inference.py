"""ONNX model loading and inference."""
import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import yaml

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def verify_model_hash(model_path: Path, expected_hash: str) -> bool:
    """Verify SHA256 hash of ONNX model.

    Args:
        model_path: Path to ONNX model
        expected_hash: Expected SHA256 hash

    Returns:
        True if hash matches, False otherwise
    """
    if not model_path.exists():
        return False

    sha256_hash = hashlib.sha256()
    with open(model_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)

    computed_hash = sha256_hash.hexdigest()
    return computed_hash == expected_hash.lower()


def load_onnx_model(
    model_path: Path,
    expected_hash: Optional[str] = None
) -> Optional[ort.InferenceSession]:
    """Load ONNX model with validation.

    Args:
        model_path: Path to ONNX model file
        expected_hash: Optional expected SHA256 hash

    Returns:
        ONNX Runtime InferenceSession or None if loading fails
    """
    if not model_path.exists():
        logger.warning(f"Model file not found: {model_path}")
        return None

    # Verify hash if provided
    if expected_hash:
        if not verify_model_hash(model_path, expected_hash):
            logger.error(f"SHA256 hash mismatch for {model_path}")
            return None

    # Validate ONNX model
    try:
        onnx_model = onnx.load(str(model_path))
        onnx.checker.check_model(onnx_model)
    except Exception as e:
        logger.error(f"ONNX model validation failed for {model_path}: {e}")
        return None

    # Create inference session
    try:
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )
        logger.info(f"Loaded ONNX model: {model_path}")
        return session
    except Exception as e:
        logger.error(f"Failed to create inference session for {model_path}: {e}")
        return None


def load_preprocessing_config(model_dir: Path) -> Dict:
    """Load preprocessing configuration from YAML.

    Args:
        model_dir: Model directory containing preprocessing.yaml

    Returns:
        Preprocessing configuration dictionary
    """
    config_path = model_dir / "preprocessing.yaml"
    if not config_path.exists():
        # Return default config
        return {
            "input_size": [224, 224],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "normalize": True,
        }

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.warning(f"Failed to load preprocessing config: {e}, using defaults")
        return {
            "input_size": [224, 224],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "normalize": True,
        }


def preprocess_image(
    image: np.ndarray,
    config: Dict,
    input_name: Optional[str] = None
) -> np.ndarray:
    """Preprocess image for ONNX inference.

    Args:
        image: Input image as numpy array (H, W, C) or (C, H, W)
        config: Preprocessing configuration
        input_name: Optional input name for model

    Returns:
        Preprocessed image array
    """
    # Ensure image is float32
    if image.dtype != np.float32:
        image = image.astype(np.float32)

    # Handle different input shapes
    if len(image.shape) == 3:
        if image.shape[2] == 3:  # (H, W, C)
            image = np.transpose(image, (2, 0, 1))  # (C, H, W)
        elif image.shape[0] == 3:  # Already (C, H, W)
            pass
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")

    # Resize if needed
    input_size = config.get("input_size", [224, 224])
    if image.shape[1] != input_size[0] or image.shape[2] != input_size[1]:
        from PIL import Image as PILImage
        import cv2
        # Convert to HWC for resize
        if image.ndim == 3 and image.shape[0] == 3:
            img_hwc = np.transpose(image, (1, 2, 0))
        else:
            img_hwc = image
        
        # Normalize to 0-255 if needed
        if img_hwc.max() <= 1.0:
            img_hwc = (img_hwc * 255).astype(np.uint8)
        elif img_hwc.dtype != np.uint8:
            img_hwc = np.clip(img_hwc, 0, 255).astype(np.uint8)
        
        # Resize using cv2
        img_resized = cv2.resize(
            img_hwc,
            (input_size[1], input_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Convert back to CHW
        if len(img_resized.shape) == 3:
            image = np.transpose(img_resized, (2, 0, 1)).astype(np.float32)
        else:
            image = img_resized.astype(np.float32)

    # Normalize
    if config.get("normalize", True):
        mean = np.array(config.get("mean", [0.485, 0.456, 0.406])).reshape(3, 1, 1)
        std = np.array(config.get("std", [0.229, 0.224, 0.225])).reshape(3, 1, 1)
        image = (image / 255.0 - mean) / std

    # Add batch dimension
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)

    return image


def infer(
    session: ort.InferenceSession,
    preprocessed: np.ndarray,
    input_name: Optional[str] = None
) -> float:
    """Run ONNX inference.

    Args:
        session: ONNX Runtime inference session
        preprocessed: Preprocessed input array
        input_name: Optional input name (uses first input if not provided)

    Returns:
        Output score as float
    """
    # Get input name
    if input_name is None:
        input_name = session.get_inputs()[0].name

    # Run inference
    outputs = session.run(None, {input_name: preprocessed})

    # Extract score (handle different output shapes)
    output = outputs[0]
    if isinstance(output, np.ndarray):
        if output.size == 1:
            score = float(output.item())
        else:
            # Take mean or first value
            score = float(output.mean())
    else:
        score = float(output)

    return score

