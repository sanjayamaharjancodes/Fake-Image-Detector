"""Frequency-domain artifact detection signal."""
from typing import Tuple

import cv2
import numpy as np
from scipy import fft

from backend.core_engine.signals.base import BaseSignal
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class FrequencySignal(BaseSignal):
    """Frequency-domain artifact detection signal."""

    def __init__(self, registry=None):
        """Initialize frequency signal."""
        super().__init__("frequency", registry)

    def _analytical_method(self, image: np.ndarray) -> Tuple[float, float]:
        """Analytical frequency-domain detection methods.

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

        # 1. 2D FFT analysis for unnatural patterns
        fft_score = self._analyze_fft_patterns(gray)

        # 2. DCT block artifact detection
        dct_score = self._detect_dct_artifacts(gray)

        # 3. High-frequency anomaly detection
        hf_score = self._detect_high_freq_anomalies(gray)

        # Combine scores
        combined_score = (fft_score * 0.4 + dct_score * 0.35 + hf_score * 0.25)

        # Normalize to 0-100
        fake_score = min(100.0, max(0.0, combined_score * 100.0))

        # Confidence
        confidence = min(1.0, (fft_score + dct_score + hf_score) / 3.0)

        return fake_score, confidence

    def _analyze_fft_patterns(self, gray: np.ndarray) -> float:
        """Analyze 2D FFT for unnatural frequency patterns.

        Args:
            gray: Grayscale image

        Returns:
            FFT anomaly score 0-1
        """
        # Compute 2D FFT
        fft_2d = fft.fft2(gray)
        fft_magnitude = np.abs(fft_2d)

        # Shift zero frequency to center
        fft_shifted = np.fft.fftshift(fft_magnitude)

        # Calculate log magnitude for better visualization
        log_magnitude = np.log1p(fft_shifted)

        # Check for unnatural patterns:
        # 1. Check for periodic patterns (grid-like artifacts)
        h, w = log_magnitude.shape
        center_h, center_w = h // 2, w // 2

        # Check radial distribution (should be smooth for natural images)
        y, x = np.ogrid[:h, :w]
        distances = np.sqrt((x - center_w)**2 + (y - center_h)**2)
        max_dist = np.sqrt(center_h**2 + center_w**2)

        # Bin by distance
        num_bins = 50
        bins = np.linspace(0, max_dist, num_bins)
        bin_indices = np.digitize(distances, bins)

        radial_profile = []
        for i in range(num_bins):
            mask = (bin_indices == i)
            if np.any(mask):
                radial_profile.append(np.mean(log_magnitude[mask]))

        # Calculate variance of radial profile (high variance = unnatural)
        if len(radial_profile) > 1:
            profile_var = np.var(radial_profile)
            anomaly_score = min(1.0, profile_var / 10.0)
        else:
            anomaly_score = 0.0

        return anomaly_score

    def _detect_dct_artifacts(self, gray: np.ndarray) -> float:
        """Detect DCT block artifacts (8x8 blocks).

        Args:
            gray: Grayscale image

        Returns:
            DCT artifact score 0-1
        """
        h, w = gray.shape
        block_size = 8

        # Calculate DCT for each block
        block_energies = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size].astype(np.float32)
                dct_block = cv2.dct(block)

                # Calculate energy distribution
                # Natural images have smooth energy decay
                # Compressed/manipulated images have abrupt changes
                energy = np.sum(dct_block**2)
                block_energies.append(energy)

        if len(block_energies) > 1:
            # Check for block boundary artifacts (high variance between blocks)
            energy_var = np.var(block_energies)
            normalized_var = min(1.0, energy_var / 10000.0)
            return normalized_var
        else:
            return 0.0

    def _detect_high_freq_anomalies(self, gray: np.ndarray) -> float:
        """Detect high-frequency anomalies.

        Args:
            gray: Grayscale image

        Returns:
            High-frequency anomaly score 0-1
        """
        # Apply high-pass filter
        kernel = np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]])
        high_freq = cv2.filter2D(gray, -1, kernel)

        # Calculate statistics
        hf_mean = np.mean(np.abs(high_freq))
        hf_std = np.std(high_freq)

        # Natural images have consistent high-frequency content
        # Manipulated images may have:
        # - Too much high-frequency (sharpening artifacts)
        # - Too little high-frequency (smoothing/blurring)
        # - Inconsistent patterns (copy-paste boundaries)

        # Check for inconsistencies
        if hf_std > 20.0 or hf_mean < 5.0 or hf_mean > 30.0:
            return 0.7  # Suspicious
        else:
            return 0.3  # Normal

