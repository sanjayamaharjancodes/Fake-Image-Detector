"""Tests for score aggregator."""
import numpy as np
import pytest

from backend.core_engine.aggregator import ScoreAggregator
from backend.core_engine.models import SignalResult


@pytest.fixture
def aggregator():
    """Create aggregator."""
    return ScoreAggregator()


@pytest.fixture
def sample_results():
    """Create sample signal results."""
    return {
        "noise": SignalResult(score=60.0, confidence=0.8, method="ml"),
        "frequency": SignalResult(score=55.0, confidence=0.75, method="ml"),
        "resampling": SignalResult(score=50.0, confidence=0.7, method="ml"),
        "physics": SignalResult(score=45.0, confidence=0.65, method="analytical"),
    }


def test_aggregate(aggregator, sample_results):
    """Test score aggregation."""
    result = aggregator.aggregate(sample_results)
    
    assert 0 <= result.fake_score <= 100
    assert result.risk_level.value in ["LOW", "MEDIUM", "HIGH", "UNCERTAIN"]
    assert result.confidence.value in ["LOW", "MEDIUM", "HIGH"]
    assert isinstance(result.uncertainty_flag, bool)
    assert len(result.signals) == 4


def test_aggregate_with_analytical_only(aggregator):
    """Test aggregation with analytical-only physics signal."""
    results = {
        "noise": SignalResult(score=60.0, confidence=0.8, method="ml"),
        "frequency": SignalResult(score=55.0, confidence=0.75, method="ml"),
        "resampling": SignalResult(score=50.0, confidence=0.7, method="ml"),
        "physics": SignalResult(score=45.0, confidence=0.5, method="analytical"),
    }
    
    result = aggregator.aggregate(results)
    
    # Should not crash
    assert 0 <= result.fake_score <= 100
    assert result.uncertainty_flag is not None

