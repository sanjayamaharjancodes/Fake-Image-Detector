"""Tests for model registry."""
import tempfile
from pathlib import Path

import pytest

from backend.core_engine.registry import ModelRegistry


@pytest.fixture
def temp_registry():
    """Create temporary registry."""
    with tempfile.TemporaryDirectory() as tmpdir:
        registry = ModelRegistry(registry_root=Path(tmpdir))
        yield registry


def test_registry_creation(temp_registry):
    """Test registry creation."""
    assert temp_registry.registry_root.exists()


def test_list_versions(temp_registry):
    """Test version listing."""
    versions = temp_registry.list_versions("noise")
    assert isinstance(versions, list)


def test_get_active_version(temp_registry):
    """Test getting active version."""
    version = temp_registry.get_active_version("noise")
    # May be None if no models exist
    assert version is None or isinstance(version, str)


def test_is_analytical_only(temp_registry):
    """Test analytical-only check."""
    is_analytical = temp_registry.is_analytical_only("physics", "v1.0.0")
    assert isinstance(is_analytical, bool)

