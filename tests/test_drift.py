"""Tests for drift detection."""
import numpy as np
import pytest

from backend.drift.detector import DriftDetector
from backend.drift.stats import (
    kolmogorov_smirnov_test,
    maximum_mean_discrepancy,
    population_stability_index,
)


def test_ks_test():
    """Test Kolmogorov-Smirnov test."""
    baseline = np.random.normal(0, 1, 1000)
    current = np.random.normal(0.1, 1, 1000)
    
    ks_stat, p_value = kolmogorov_smirnov_test(baseline, current)
    
    assert 0 <= ks_stat <= 1
    assert 0 <= p_value <= 1


def test_psi():
    """Test Population Stability Index."""
    baseline = np.random.normal(0, 1, 1000)
    current = np.random.normal(0.1, 1, 1000)
    
    psi = population_stability_index(baseline, current)
    
    assert psi >= 0


def test_mmd():
    """Test Maximum Mean Discrepancy."""
    baseline = np.random.randn(100, 64)
    current = np.random.randn(100, 64)
    
    mmd = maximum_mean_discrepancy(baseline, current)
    
    assert mmd >= 0


def test_drift_detector():
    """Test drift detector."""
    detector = DriftDetector()
    
    # Record some data
    for i in range(100):
        detector.record_input(float(i))
        detector.record_score("noise", float(i % 100))
    
    # Start monitoring
    detector.start()
    
    # Should not crash
    assert detector._running is True
    
    detector.stop()

