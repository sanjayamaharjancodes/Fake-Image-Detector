"""Physics consistency signal (illumination, shadows, edges)."""
from typing import Tuple

import cv2
import numpy as np

from backend.core_engine.signals.base import BaseSignal
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class PhysicsSignal(BaseSignal):
    """Physics consistency detection signal."""

    def __init__(self, registry=None):
        """Initialize physics signal."""
        super().__init__("physics", registry)

    def _analytical_method(self, image: np.ndarray) -> Tuple[float, float]:
        """Analytical physics consistency methods.

        Args:
            image: Input image (H, W, C) uint8

        Returns:
            Tuple of (score 0-100, confidence 0-1)
        """
        # Ensure RGB
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        image_float = image.astype(np.float32)

        # 1. Illumination direction estimation
        illumination_score = self._analyze_illumination(image_float)

        # 2. Shadow consistency analysis
        shadow_score = self._analyze_shadows(image_float)

        # 3. Edge/contour consistency checks
        edge_score = self._check_edge_consistency(image_float)

        # Combine scores
        combined_score = (illumination_score * 0.35 + shadow_score * 0.35 + edge_score * 0.3)

        # Normalize to 0-100
        fake_score = min(100.0, max(0.0, combined_score * 100.0))

        # Confidence
        confidence = min(1.0, (illumination_score + shadow_score + edge_score) / 3.0)

        return fake_score, confidence

    def _analyze_illumination(self, image: np.ndarray) -> float:
        """Analyze illumination direction and consistency.

        Args:
            image: RGB image (H, W, 3) float32

        Returns:
            Illumination inconsistency score 0-1
        """
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Estimate illumination gradient
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Calculate gradient magnitude and direction
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)

        # Natural illumination should be relatively consistent
        # Check for inconsistent illumination directions
        h, w = direction.shape

        # Divide into regions and check direction consistency
        regions = [
            direction[:h//2, :w//2],      # Top-left
            direction[:h//2, w//2:],      # Top-right
            direction[h//2:, :w//2],      # Bottom-left
            direction[h//2:, w//2:],      # Bottom-right
        ]

        region_directions = []
        for region in regions:
            # Get dominant direction (mode of angles)
            region_flat = region.flatten()
            # Use circular mean for angles
            sin_mean = np.mean(np.sin(region_flat))
            cos_mean = np.mean(np.cos(region_flat))
            mean_direction = np.arctan2(sin_mean, cos_mean)
            region_directions.append(mean_direction)

        # Check variance in directions (high variance = inconsistent)
        if len(region_directions) > 1:
            # Convert to unit vectors for proper circular statistics
            dir_vectors = np.array([
                [np.cos(d), np.sin(d)] for d in region_directions
            ])
            centroid = np.mean(dir_vectors, axis=0)
            distances = [np.linalg.norm(v - centroid) for v in dir_vectors]
            inconsistency = np.mean(distances)
            return min(1.0, inconsistency * 2.0)
        else:
            return 0.0

    def _analyze_shadows(self, image: np.ndarray) -> float:
        """Analyze shadow consistency.

        Args:
            image: RGB image (H, W, 3) float32

        Returns:
            Shadow inconsistency score 0-1
        """
        # Convert to LAB color space for better shadow analysis
        image_uint8 = image.astype(np.uint8)
        lab = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)

        # Shadows should have consistent properties:
        # - Lower luminance
        # - Similar color (chroma preserved)
        # - Smooth transitions

        # Detect shadow regions (low luminance)
        shadow_threshold = np.percentile(l_channel, 25)
        shadow_mask = l_channel < shadow_threshold

        if np.any(shadow_mask):
            # Check chroma consistency in shadow regions
            a_channel = lab[:, :, 1].astype(np.float32)
            b_channel = lab[:, :, 2].astype(np.float32)

            shadow_a = a_channel[shadow_mask]
            shadow_b = b_channel[shadow_mask]

            # Natural shadows maintain color consistency
            # Inconsistent chroma in shadows indicates manipulation
            a_std = np.std(shadow_a)
            b_std = np.std(shadow_b)

            # High std indicates inconsistency
            inconsistency = (a_std + b_std) / 2.0
            return min(1.0, inconsistency / 20.0)
        else:
            return 0.0  # No shadows detected

    def _check_edge_consistency(self, image: np.ndarray) -> float:
        """Check edge and contour consistency.

        Args:
            image: RGB image (H, W, 3) float32

        Returns:
            Edge inconsistency score 0-1
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)

        # Detect edges
        edges = cv2.Canny(gray, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return 0.0

        # Check for inconsistencies:
        # 1. Abrupt changes in edge direction
        # 2. Unnatural edge patterns
        # 3. Inconsistent edge strength

        inconsistencies = []

        for contour in contours:
            if len(contour) < 10:
                continue

            # Calculate edge directions
            points = contour.reshape(-1, 2)
            directions = []

            for i in range(1, len(points)):
                dx = points[i][0] - points[i-1][0]
                dy = points[i][1] - points[i-1][1]
                if dx != 0 or dy != 0:
                    direction = np.arctan2(dy, dx)
                    directions.append(direction)

            if len(directions) > 1:
                # Check for abrupt direction changes
                direction_diffs = np.diff(directions)
                # Normalize to [-pi, pi]
                direction_diffs = np.arctan2(
                    np.sin(direction_diffs),
                    np.cos(direction_diffs)
                )
                abrupt_changes = np.sum(np.abs(direction_diffs) > np.pi / 3)
                inconsistency_ratio = abrupt_changes / len(direction_diffs)
                inconsistencies.append(inconsistency_ratio)

        if inconsistencies:
            avg_inconsistency = np.mean(inconsistencies)
            return min(1.0, avg_inconsistency * 2.0)
        else:
            return 0.0

