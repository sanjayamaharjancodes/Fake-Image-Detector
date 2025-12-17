"""Tests for API endpoints."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.main import app

client = TestClient(app)


def create_test_image() -> bytes:
    """Create test image bytes."""
    img = Image.new("RGB", (224, 224), color="red")
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    return img_bytes.getvalue()


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200


def test_evidence_endpoint_no_auth():
    """Test evidence endpoint without auth."""
    image_bytes = create_test_image()
    response = client.post(
        "/v1/evidence",
        files={"image": ("test.png", image_bytes, "image/png")}
    )
    # Should return 403 or 401 without auth
    assert response.status_code in [401, 403]


def test_evidence_endpoint_with_auth():
    """Test evidence endpoint with auth."""
    # Note: This test requires registry to be initialized
    # In real tests, mock the signals and registry
    pass

