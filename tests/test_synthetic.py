"""Tests for synthetic attacks."""
import numpy as np
import pytest

from backend.synthetic.attacks import (
    add_noise,
    apply_attack_chain,
    jpeg_recompress,
    local_edit,
    resample,
)


@pytest.fixture
def test_image():
    """Create test image."""
    return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)


def test_jpeg_recompress(test_image):
    """Test JPEG recompression."""
    result, metadata = jpeg_recompress(test_image, quality=75)
    
    assert result.shape == test_image.shape
    assert result.dtype == np.uint8
    assert metadata["attack_type"] == "jpeg_recompress"


def test_add_noise_gaussian(test_image):
    """Test Gaussian noise."""
    result, metadata = add_noise(test_image, "gaussian", std=10.0)
    
    assert result.shape == test_image.shape
    assert metadata["attack_type"] == "gaussian_noise"


def test_resample_scale(test_image):
    """Test resampling scale."""
    result, metadata = resample(test_image, "scale", scale_factor=0.8)
    
    assert result.shape == test_image.shape
    assert metadata["attack_type"] == "resample_scale"


def test_local_edit_copy_move(test_image):
    """Test copy-move local edit."""
    result, metadata = local_edit(
        test_image,
        "copy_move",
        src_x=50,
        src_y=50,
        src_w=30,
        src_h=30,
        dst_x=150,
        dst_y=150
    )
    
    assert result.shape == test_image.shape
    assert metadata["attack_type"] == "copy_move"


def test_attack_chain(test_image):
    """Test attack chain."""
    attacks = [
        {"type": "jpeg_recompress", "params": {"quality": 80}},
        {"type": "gaussian_noise", "params": {"std": 5.0}},
    ]
    
    result, metadata_list = apply_attack_chain(test_image, attacks)
    
    assert result.shape == test_image.shape
    assert len(metadata_list) == 2

