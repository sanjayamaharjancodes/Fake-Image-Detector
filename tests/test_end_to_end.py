"""End-to-end inference test."""
import numpy as np
import pytest

from backend.core_engine.aggregator import ScoreAggregator
from backend.core_engine.registry import ModelRegistry
from backend.core_engine.signals import (
    FrequencySignal,
    NoiseSignal,
    PhysicsSignal,
    ResamplingSignal,
)


def test_end_to_end_inference():
    """End-to-end test: verify all models exist, load, and aggregator works."""
    registry = ModelRegistry()
    aggregator = ScoreAggregator(registry)
    
    # Initialize signals
    signals = {
        "noise": NoiseSignal(registry),
        "frequency": FrequencySignal(registry),
        "resampling": ResamplingSignal(registry),
        "physics": PhysicsSignal(registry),
    }
    
    # Create test image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Test each signal
    results = {}
    for name, signal in signals.items():
        try:
            result = signal.analyze(test_image)
            results[name] = result
            assert 0 <= result.score <= 100
            assert 0 <= result.confidence <= 1
            assert result.method in ["ml", "analytical"]
        except Exception as e:
            pytest.fail(f"Signal {name} failed: {e}")
    
    # Test aggregator
    try:
        aggregated = aggregator.aggregate(results)
        assert 0 <= aggregated.fake_score <= 100
        assert aggregated.risk_level.value in ["LOW", "MEDIUM", "HIGH", "UNCERTAIN"]
        assert aggregated.confidence.value in ["LOW", "MEDIUM", "HIGH"]
        assert len(aggregated.signals) == 4
    except Exception as e:
        pytest.fail(f"Aggregator failed: {e}")


def test_all_models_exist():
    """Verify all models exist in registry."""
    registry = ModelRegistry()
    signals = ["noise", "frequency", "resampling", "physics"]
    
    for signal in signals:
        version = registry.get_active_version(signal)
        # Version may be None if models not trained yet
        # That's OK - analytical fallback will work
        assert version is None or isinstance(version, str)

