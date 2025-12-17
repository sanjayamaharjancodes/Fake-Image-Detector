"""Resampling and interpolation artifact detection signal."""
from typing import Tuple

import cv2
import numpy as np
from scipy import signal

from backend.core_engine.signals.base import BaseSignal
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class ResamplingSignal(BaseSignal):
    """Resampling and interpolation artifact detection signal."""

    def __init__(self, registry=None):
        """Initialize resampling signal."""
        super().__init__("resampling", registry)

    def _analytical_method(self, image: np.ndarray) -> Tuple[float, float]:
        """Analytical resampling detection methods.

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

        # 1. Periodicity analysis via autocorrelation
        periodicity_score = self._detect_periodicity(gray)

        # 2. Edge consistency checks
        edge_score = self._check_edge_consistency(gray)

        # 3. Interpolation artifact detection
        interpolation_score = self._detect_interpolation_artifacts(gray)

        # Combine scores
        combined_score = (periodicity_score * 0.4 + edge_score * 0.3 + interpolation_score * 0.3)

        # Normalize to 0-100
        fake_score = min(100.0, max(0.0, combined_score * 100.0))

        # Confidence
        confidence = min(1.0, (periodicity_score + edge_score + interpolation_score) / 3.0)

        return fake_score, confidence

    def _detect_periodicity(self, gray: np.ndarray) -> float:
        """Detect periodic patterns via autocorrelation.

        Args:
            gray: Grayscale image

        Returns:
            Periodicity score 0-1
        """
        # Sample a row from the middle of the image
        h, w = gray.shape
        row = gray[h // 2, :]

        # Compute autocorrelation
        autocorr = np.correlate(row, row, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]

        # Normalize
        if autocorr[0] > 0:
            autocorr = autocorr / autocorr[0]

        # Find peaks (periodic patterns)
        # Resampling often creates periodic artifacts
        peaks, _ = signal.find_peaks(autocorr[1:], height=0.3, distance=2)

        if len(peaks) > 0:
            # Strong periodic pattern indicates resampling
            peak_heights = autocorr[peaks + 1]
            max_peak = np.max(peak_heights)
            return min(1.0, max_peak * 2.0)
        else:
            return 0.2  # No strong periodicity

    def _check_edge_consistency(self, gray: np.ndarray) -> float:
        """Check edge consistency (resampling creates inconsistent edges).

        Args:
            gray: Grayscale image

        Returns:
            Edge inconsistency score 0-1
        """
        # Detect edges using Canny
        # Ensure uint8
        gray_uint8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
        try:
            edges = cv2.Canny(gray_uint8, 50, 150)
        except Exception:
            # Fallback: use Sobel
            sobelx = cv2.Sobel(gray_uint8, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray_uint8, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobelx**2 + sobely**2) > 50
            edges = edges.astype(np.uint8) * 255

        # Calculate edge density in different regions
        h, w = edges.shape
        regions = [
            edges[:h//2, :w//2],      # Top-left
            edges[:h//2, w//2:],      # Top-right
            edges[h//2:, :w//2],      # Bottom-left
            edges[h//2:, w//2:],      # Bottom-right
        ]

        edge_densities = [np.sum(region > 0) / region.size for region in regions]

        # Check for inconsistencies (resampling may create uneven edge distribution)
        if len(edge_densities) > 1:
            density_var = np.var(edge_densities)
            inconsistency_score = min(1.0, density_var * 10.0)
        else:
            inconsistency_score = 0.0

        return inconsistency_score

    def _detect_interpolation_artifacts(self, gray: np.ndarray) -> float:
        """Detect interpolation artifacts.

        Args:
            gray: Grayscale image

        Returns:
            Interpolation artifact score 0-1
        """
        # Apply Laplacian to detect sharp transitions
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)

        # Interpolation artifacts create specific patterns:
        # - Ringing artifacts near edges
        # - Aliasing patterns
        # - Inconsistent gradient directions

        # Check for ringing (oscillations near edges)
        laplacian_abs = np.abs(laplacian)
        edge_mask = laplacian_abs > np.percentile(laplacian_abs, 90)

        if np.any(edge_mask):
            # Check for oscillations (sign changes) near edges
            laplacian_signed = np.sign(laplacian)
            oscillations = 0

            # Sample around edges
            kernel = np.array([[-1, -1, -1],
                              [-1,  8, -1],
                              [-1, -1, -1]])
            edge_regions = signal.convolve2d(
                edge_mask.astype(float),
                kernel,
                mode='same'
            )

            # High oscillation count indicates ringing
            oscillation_regions = np.sum(np.abs(edge_regions) > 2)
            total_edges = np.sum(edge_mask)

            if total_edges > 0:
                oscillation_ratio = oscillation_regions / total_edges
                artifact_score = min(1.0, oscillation_ratio * 5.0)
            else:
                artifact_score = 0.0
        else:
            artifact_score = 0.0

        return artifact_score

