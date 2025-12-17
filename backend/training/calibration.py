"""Calibration using Platt scaling and isotonic regression."""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def platt_scaling(
    scores: np.ndarray,
    labels: np.ndarray
) -> Dict:
    """Apply Platt scaling calibration.

    Args:
        scores: Raw model scores (0-100)
        labels: True labels (0=real, 1=fake)

    Returns:
        Calibration parameters dictionary
    """
    # Normalize scores to [0, 1]
    scores_norm = scores / 100.0

    # Fit logistic regression
    lr = LogisticRegression()
    lr.fit(scores_norm.reshape(-1, 1), labels)

    # Extract parameters
    A = lr.coef_[0][0]
    B = lr.intercept_[0]

    return {
        "type": "platt",
        "A": float(A),
        "B": float(B)
    }


def isotonic_calibration(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10
) -> Dict:
    """Apply isotonic regression calibration.

    Args:
        scores: Raw model scores (0-100)
        labels: True labels (0=real, 1=fake)
        n_bins: Number of bins

    Returns:
        Calibration parameters dictionary
    """
    # Normalize scores to [0, 1]
    scores_norm = scores / 100.0

    # Fit isotonic regression
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(scores_norm, labels)

    # Create mapping
    test_scores = np.linspace(0, 1, n_bins)
    calibrated = iso.predict(test_scores)

    mapping = [[float(x), float(y)] for x, y in zip(test_scores, calibrated)]

    return {
        "type": "isotonic",
        "mapping": mapping
    }


def calibrate_model(
    scores: np.ndarray,
    labels: np.ndarray,
    method: str = "platt"
) -> Dict:
    """Calibrate model scores.

    Args:
        scores: Raw model scores
        labels: True labels
        method: Calibration method ("platt" or "isotonic")

    Returns:
        Calibration parameters
    """
    if method == "platt":
        return platt_scaling(scores, labels)
    elif method == "isotonic":
        return isotonic_calibration(scores, labels)
    else:
        raise ValueError(f"Unknown calibration method: {method}")


def save_calibration(
    calibration: Dict,
    output_path: Path
) -> None:
    """Save calibration parameters to JSON.

    Args:
        calibration: Calibration parameters
        output_path: Output file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(calibration, f, indent=2)

    logger.info(f"Saved calibration to {output_path}")

