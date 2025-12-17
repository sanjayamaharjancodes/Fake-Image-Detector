"""Synthetic attack transformations for testing."""
import json
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def jpeg_recompress(
    image: np.ndarray,
    quality: int = 75
) -> Tuple[np.ndarray, Dict]:
    """Apply JPEG recompression attack.

    Args:
        image: Input image (H, W, C) uint8
        quality: JPEG quality 1-100

    Returns:
        Tuple of (transformed image, metadata)
    """
    # Ensure uint8
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    # Encode to JPEG
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encimg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_param)

    # Decode back
    decimg = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    result = cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)

    metadata = {
        "attack_type": "jpeg_recompress",
        "quality": quality
    }

    return result, metadata


def add_noise(
    image: np.ndarray,
    noise_type: str = "gaussian",
    **params
) -> Tuple[np.ndarray, Dict]:
    """Add noise to image.

    Args:
        image: Input image (H, W, C) uint8
        noise_type: Type of noise: "gaussian" or "salt_pepper"
        **params: Noise parameters

    Returns:
        Tuple of (transformed image, metadata)
    """
    # Ensure float for noise addition
    image_float = image.astype(np.float32)

    if noise_type == "gaussian":
        mean = params.get("mean", 0.0)
        std = params.get("std", 10.0)
        noise = np.random.normal(mean, std, image.shape)
        result_float = image_float + noise
        result = np.clip(result_float, 0, 255).astype(np.uint8)

        metadata = {
            "attack_type": "gaussian_noise",
            "mean": mean,
            "std": std
        }

    elif noise_type == "salt_pepper":
        amount = params.get("amount", 0.05)
        salt_vs_pepper = params.get("salt_vs_pepper", 0.5)

        # Generate salt and pepper noise
        noise = np.random.random(image.shape[:2])
        salt = noise > (1 - amount * salt_vs_pepper)
        pepper = noise < (amount * (1 - salt_vs_pepper))

        result = image.copy()
        if len(image.shape) == 3:
            result[salt, :] = 255
            result[pepper, :] = 0
        else:
            result[salt] = 255
            result[pepper] = 0

        metadata = {
            "attack_type": "salt_pepper_noise",
            "amount": amount,
            "salt_vs_pepper": salt_vs_pepper
        }

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return result, metadata


def resample(
    image: np.ndarray,
    transform_type: str = "scale",
    **params
) -> Tuple[np.ndarray, Dict]:
    """Apply resampling transformation.

    Args:
        image: Input image (H, W, C) uint8
        transform_type: Type of transform: "scale", "rotate", "shear"
        **params: Transform parameters

    Returns:
        Tuple of (transformed image, metadata)
    """
    h, w = image.shape[:2]

    if transform_type == "scale":
        scale_factor = params.get("scale_factor", 0.8)
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)

        # Resize down then up (creates resampling artifacts)
        downsampled = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )
        result = cv2.resize(
            downsampled,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

        metadata = {
            "attack_type": "resample_scale",
            "scale_factor": scale_factor
        }

    elif transform_type == "rotate":
        angle = params.get("angle", 5.0)
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        metadata = {
            "attack_type": "resample_rotate",
            "angle": angle
        }

    elif transform_type == "shear":
        shear_x = params.get("shear_x", 0.1)
        shear_y = params.get("shear_y", 0.0)

        matrix = np.array([
            [1, shear_x, 0],
            [shear_y, 1, 0]
        ], dtype=np.float32)

        result = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        metadata = {
            "attack_type": "resample_shear",
            "shear_x": shear_x,
            "shear_y": shear_y
        }

    else:
        raise ValueError(f"Unknown transform type: {transform_type}")

    return result, metadata


def local_edit(
    image: np.ndarray,
    edit_type: str = "copy_move",
    **params
) -> Tuple[np.ndarray, Dict]:
    """Apply local editing attack.

    Args:
        image: Input image (H, W, C) uint8
        edit_type: Type of edit: "copy_move", "object_removal", "object_insertion"
        **params: Edit parameters

    Returns:
        Tuple of (transformed image, metadata)
    """
    h, w = image.shape[:2]
    result = image.copy()

    if edit_type == "copy_move":
        # Copy a region and paste it elsewhere
        src_x = params.get("src_x", w // 4)
        src_y = params.get("src_y", h // 4)
        src_w = params.get("src_w", w // 8)
        src_h = params.get("src_h", h // 8)

        dst_x = params.get("dst_x", 3 * w // 4)
        dst_y = params.get("dst_y", 3 * h // 4)

        # Copy region
        src_region = image[src_y:src_y+src_h, src_x:src_x+src_w].copy()

        # Paste
        result[dst_y:dst_y+src_h, dst_x:dst_x+src_w] = src_region

        metadata = {
            "attack_type": "copy_move",
            "src": {"x": src_x, "y": src_y, "w": src_w, "h": src_h},
            "dst": {"x": dst_x, "y": dst_y}
        }

    elif edit_type == "object_removal":
        # Remove object by inpainting
        x = params.get("x", w // 2)
        y = params.get("y", h // 2)
        radius = params.get("radius", min(w, h) // 10)

        # Create mask
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)

        # Inpaint
        result = cv2.inpaint(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            mask,
            radius,
            cv2.INPAINT_TELEA
        )
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        metadata = {
            "attack_type": "object_removal",
            "x": x,
            "y": y,
            "radius": radius
        }

    elif edit_type == "object_insertion":
        # Insert a simple shape (simulating object insertion)
        x = params.get("x", w // 2)
        y = params.get("y", h // 2)
        radius = params.get("radius", min(w, h) // 20)
        color = params.get("color", [255, 0, 0])  # Red

        # Draw circle
        cv2.circle(result, (x, y), radius, color, -1)

        metadata = {
            "attack_type": "object_insertion",
            "x": x,
            "y": y,
            "radius": radius,
            "color": color
        }

    else:
        raise ValueError(f"Unknown edit type: {edit_type}")

    return result, metadata


def apply_attack_chain(
    image: np.ndarray,
    attacks: List[Dict]
) -> Tuple[np.ndarray, List[Dict]]:
    """Apply a chain of attacks.

    Args:
        image: Input image
        attacks: List of attack dictionaries with 'type' and 'params'

    Returns:
        Tuple of (transformed image, list of metadata)
    """
    result = image
    metadata_list = []

    for attack in attacks:
        attack_type = attack.get("type")
        params = attack.get("params", {})

        if attack_type == "jpeg_recompress":
            result, meta = jpeg_recompress(result, **params)
        elif attack_type == "gaussian_noise":
            result, meta = add_noise(result, "gaussian", **params)
        elif attack_type == "salt_pepper_noise":
            result, meta = add_noise(result, "salt_pepper", **params)
        elif attack_type == "resample_scale":
            result, meta = resample(result, "scale", **params)
        elif attack_type == "resample_rotate":
            result, meta = resample(result, "rotate", **params)
        elif attack_type == "resample_shear":
            result, meta = resample(result, "shear", **params)
        elif attack_type == "copy_move":
            result, meta = local_edit(result, "copy_move", **params)
        elif attack_type == "object_removal":
            result, meta = local_edit(result, "object_removal", **params)
        elif attack_type == "object_insertion":
            result, meta = local_edit(result, "object_insertion", **params)
        else:
            logger.warning(f"Unknown attack type: {attack_type}, skipping")
            continue

        metadata_list.append(meta)

    return result, metadata_list

