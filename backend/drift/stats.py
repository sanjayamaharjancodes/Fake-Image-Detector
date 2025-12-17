"""Statistical tests for drift detection."""
from typing import Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import pairwise_distances

from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


def kolmogorov_smirnov_test(
    baseline: np.ndarray,
    current: np.ndarray
) -> Tuple[float, float]:
    """Kolmogorov-Smirnov test for distribution drift.

    Args:
        baseline: Baseline distribution samples
        current: Current distribution samples

    Returns:
        Tuple of (KS statistic, p-value)
    """
    statistic, p_value = stats.ks_2samp(baseline, current)
    return statistic, p_value


def population_stability_index(
    baseline: np.ndarray,
    current: np.ndarray,
    bins: int = 10
) -> float:
    """Calculate Population Stability Index (PSI).

    Args:
        baseline: Baseline distribution samples
        current: Current distribution samples
        bins: Number of bins for histogram

    Returns:
        PSI value (higher = more drift)
    """
    # Create bins based on baseline distribution
    min_val = min(np.min(baseline), np.min(current))
    max_val = max(np.max(baseline), np.max(current))
    bin_edges = np.linspace(min_val, max_val, bins + 1)

    # Calculate histograms
    baseline_hist, _ = np.histogram(baseline, bins=bin_edges)
    current_hist, _ = np.histogram(current, bins=bin_edges)

    # Normalize to probabilities
    baseline_prob = baseline_hist / (np.sum(baseline_hist) + 1e-10)
    current_prob = current_hist / (np.sum(current_hist) + 1e-10)

    # Calculate PSI
    psi = 0.0
    for i in range(bins):
        if baseline_prob[i] > 0:
            psi += (current_prob[i] - baseline_prob[i]) * np.log(
                current_prob[i] / (baseline_prob[i] + 1e-10)
            )

    return psi


def maximum_mean_discrepancy(
    baseline: np.ndarray,
    current: np.ndarray,
    kernel: str = "rbf",
    gamma: float = 1.0
) -> float:
    """Calculate Maximum Mean Discrepancy (MMD).

    Args:
        baseline: Baseline feature embeddings (n_samples, n_features)
        current: Current feature embeddings (n_samples, n_features)
        kernel: Kernel type ("rbf" or "linear")
        gamma: RBF kernel parameter

    Returns:
        MMD value (higher = more drift)
    """
    # Ensure 2D arrays
    if baseline.ndim == 1:
        baseline = baseline.reshape(-1, 1)
    if current.ndim == 1:
        current = current.reshape(-1, 1)

    if kernel == "rbf":
        # RBF kernel: k(x, y) = exp(-gamma * ||x - y||^2)
        def rbf_kernel(X, Y):
            pairwise_dists = pairwise_distances(X, Y, metric="euclidean")
            return np.exp(-gamma * pairwise_dists ** 2)

        k_bb = rbf_kernel(baseline, baseline)
        k_cc = rbf_kernel(current, current)
        k_bc = rbf_kernel(baseline, current)

    elif kernel == "linear":
        # Linear kernel: k(x, y) = x^T y
        k_bb = np.dot(baseline, baseline.T)
        k_cc = np.dot(current, current.T)
        k_bc = np.dot(baseline, current.T)

    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    # MMD^2 = E[k(x, x')] - 2*E[k(x, y)] + E[k(y, y')]
    mmd_squared = (
        np.mean(k_bb) - 2 * np.mean(k_bc) + np.mean(k_cc)
    )

    return np.sqrt(max(0, mmd_squared))

