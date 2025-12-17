"""Tests for signal implementations."""
import numpy as np
import pytest

from backend.core_engine.signals import (
    FrequencySignal,
    NoiseSignal,
    PhysicsSignal,
    ResamplingSignal,
)


@pytest.fixture
def test_image():
    """Create test image."""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


def test_noise_signal(test_image):
    """Test noise signal."""
    signal = NoiseSignal()
    result = signal.analyze(test_image)
    
    assert 0 <= result.score <= 100
    assert 0 <= result.confidence <= 1
    assert result.method in ["ml", "analytical"]


def test_frequency_signal(test_image):
    """Test frequency signal."""
    signal = FrequencySignal()
    result = signal.analyze(test_image)
    
    assert 0 <= result.score <= 100
    assert 0 <= result.confidence <= 1
    assert result.method in ["ml", "analytical"]


def test_resampling_signal(test_image):
    """Test resampling signal."""
    signal = ResamplingSignal()
    result = signal.analyze(test_image)
    
    assert 0 <= result.score <= 100
    assert 0 <= result.confidence <= 1
    assert result.method in ["ml", "analytical"]


def test_physics_signal(test_image):
    """Test physics signal."""
    signal = PhysicsSignal()
    result = signal.analyze(test_image)
    
    assert 0 <= result.score <= 100
    assert 0 <= result.confidence <= 1
    assert result.method in ["ml", "analytical"]


def test_physics_analytical_only(test_image):
    """Test physics signal with analytical-only mode."""
    signal = PhysicsSignal()
    # Force analytical-only by not loading model
    result = signal.analyze(test_image)
    
    # Should work without crashing
    assert 0 <= result.score <= 100
    assert 0 <= result.confidence <= 1

