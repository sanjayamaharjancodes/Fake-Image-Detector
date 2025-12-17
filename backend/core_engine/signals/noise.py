"""Noise and sensor inconsistency signal."""
from typing import Tuple

import cv2
import numpy as np
from scipy import ndimage, signal

from backend.core_engine.signals.base import BaseSignal
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class NoiseSignal(BaseSignal):
    """Noise and sensor inconsistency detection signal."""

    def __init__(self, registry=None):
        """Initialize noise signal."""
        super().__init__("noise", registry)

    def _analytical_method(self, image: np.ndarray) -> Tuple[float, float]:
        """Analytical noise detection methods.

        Args:
            image: Input image (H, W, C) uint8

        Returns:
            Tuple of (score 0-100, confidence 0-1)
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        gray = gray.astype(np.float32)

        # 1. PRNU extraction using Wiener filter
        prnu_score = self._detect_prnu(gray)

        # 2. Gaussian noise estimation
        noise_score = self._estimate_gaussian_noise(gray)

        # 3. JPEG block artifact detection
        jpeg_score = self._detect_jpeg_artifacts(image)

        # Combine scores (higher = more suspicious)
        combined_score = (prnu_score * 0.4 + noise_score * 0.3 + jpeg_score * 0.3)

        # Normalize to 0-100
        fake_score = min(100.0, max(0.0, combined_score * 100.0))

        # Confidence based on consistency of indicators
        confidence = min(1.0, (prnu_score + noise_score + jpeg_score) / 3.0)

        return fake_score, confidence

    def _detect_prnu(self, gray: np.ndarray) -> float:
        """Detect PRNU (Photo Response Non-Uniformity) inconsistencies.

        Args:
            gray: Grayscale image

        Returns:
            PRNU inconsistency score 0-1
        """
        # Apply high-pass filter to extract noise
        # Use scipy signal instead of cv2 to avoid format issues
        kernel = np.array([[-1, -1, -1],
                          [-1,  8, -1],
                          [-1, -1, -1]])
        noise = signal.convolve2d(gray, kernel, mode='same', boundary='symm')

        # Calculate variance of noise pattern
        noise_var = np.var(noise)

        # Normalize by image variance
        image_var = np.var(gray)
        if image_var > 0:
            prnu_ratio = noise_var / image_var
        else:
            prnu_ratio = 0.0

        # Higher ratio indicates more inconsistency (suspicious)
        return min(1.0, prnu_ratio * 10.0)

    def _estimate_gaussian_noise(self, gray: np.ndarray) -> float:
        """Estimate Gaussian noise level.

        Args:
            gray: Grayscale image

        Returns:
            Noise level score 0-1
        """
        # Apply Laplacian operator to detect edges/noise
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_level = np.std(laplacian)

        # Normalize (typical range 0-50 for natural images)
        normalized_noise = min(1.0, noise_level / 50.0)

        # Very low or very high noise is suspicious
        if normalized_noise < 0.1 or normalized_noise > 0.8:
            return 0.7  # Suspicious
        else:
            return 0.3  # Normal

    def _detect_jpeg_artifacts(self, image: np.ndarray) -> float:
        """Detect JPEG compression artifacts.

        Args:
            image: Input image

        Returns:
            JPEG artifact score 0-1
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Apply DCT to detect block artifacts (JPEG uses 8x8 blocks)
        h, w = gray.shape
        block_size = 8

        # Calculate DCT for each block
        artifacts = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size].astype(np.float32)
                dct_block = cv2.dct(block)

                # Check for quantization artifacts (high frequency components)
                # In heavily compressed JPEG, high frequencies are zeroed
                high_freq = np.sum(np.abs(dct_block[4:, 4:]))
                low_freq = np.sum(np.abs(dct_block[:4, :4]))

                if low_freq > 0:
                    ratio = high_freq / low_freq
                    artifacts.append(ratio)

        if artifacts:
            # Low ratio indicates compression artifacts
            avg_ratio = np.mean(artifacts)
            artifact_score = 1.0 - min(1.0, avg_ratio / 0.5)
        else:
            artifact_score = 0.0

        return artifact_score

