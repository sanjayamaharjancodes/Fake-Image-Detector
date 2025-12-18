"""Base signal abstract class."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from backend.core_engine.models import SignalResult
from backend.core_engine.onnx_inference import (
    infer,
    load_onnx_model,
    load_preprocessing_config,
    preprocess_image,
)
from backend.core_engine.registry import ModelRegistry
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class BaseSignal(ABC):
    """Abstract base class for forensic signals."""

    def __init__(self, signal_name: str, registry: Optional[ModelRegistry] = None):
        """Initialize signal.

        Args:
            signal_name: Name of the signal (noise, frequency, resampling, physics)
            registry: Model registry instance
        """
        self.signal_name = signal_name
        self.registry = registry or ModelRegistry()
        self._session: Optional[ort.InferenceSession] = None
        self._pytorch_model: Optional[nn.Module] = None
        self._preprocessing_config: Optional[dict] = None
        self._analytical_only = False
        self._use_pytorch = False
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _check_analytical_only(self, version: str) -> bool:
        """Check if signal is analytical-only.

        Args:
            version: Model version

        Returns:
            True if analytical-only
        """
        return self.registry.is_analytical_only(self.signal_name, version)

    def load_model(self, version: Optional[str] = None) -> Union[ort.InferenceSession, nn.Module, None]:
        """Load ONNX or PyTorch model from registry.

        Args:
            version: Model version (defaults to active version)

        Returns:
            InferenceSession, PyTorch model, or None if unavailable
        """
        if version is None:
            version = self.registry.get_active_version(self.signal_name)
            if version is None:
                logger.warning(f"No active version found for {self.signal_name}")
                return None

        # Check if analytical-only
        if self._check_analytical_only(version):
            logger.info(f"{self.signal_name} is analytical-only, skipping ML model load")
            self._analytical_only = True
            return None

        model_dir = self.registry.get_model_dir(self.signal_name, version)
        onnx_path = model_dir / "model.onnx"
        pytorch_path = model_dir / "model.pth"

        # Load preprocessing config
        self._preprocessing_config = load_preprocessing_config(model_dir)

        # Try ONNX first
        if onnx_path.exists():
            expected_hash = self.registry.get_sha256_hash(self.signal_name, version)
            session = load_onnx_model(onnx_path, expected_hash)
            if session:
                self._session = session
                self._use_pytorch = False
                logger.info(f"Loaded ONNX model for {self.signal_name} version {version}")
                return session

        # Fallback to PyTorch model
        if pytorch_path.exists():
            try:
                from backend.training.model_builder import SimpleCNN
                model = SimpleCNN(num_classes=1)
                model.load_state_dict(torch.load(pytorch_path, map_location=self._device))
                model.to(self._device)
                model.eval()
                self._pytorch_model = model
                self._use_pytorch = True
                logger.info(f"Loaded PyTorch model for {self.signal_name} version {version}")
                return model
            except Exception as e:
                logger.warning(f"Failed to load PyTorch model: {e}")

        logger.warning(f"No model found for {self.signal_name}, using analytical")
        self._analytical_only = True
        return None

    def _ml_inference(
        self,
        image: np.ndarray,
        session: Optional[ort.InferenceSession] = None
    ) -> Tuple[float, float]:
        """Run ML model inference (ONNX or PyTorch).

        Args:
            image: Input image as numpy array
            session: Optional inference session (uses self._session if not provided)

        Returns:
            Tuple of (score 0-100, confidence 0-1)
        """
        if self._preprocessing_config is None:
            raise ValueError("No preprocessing config available")

        # Preprocess image
        preprocessed = preprocess_image(image, self._preprocessing_config)

        # Use PyTorch model if available
        if self._use_pytorch and self._pytorch_model is not None:
            raw_score = self._pytorch_inference(preprocessed)
        else:
            # Use ONNX
            if session is None:
                session = self._session
            if session is None:
                raise ValueError("No inference session available")
            raw_score = infer(session, preprocessed)

        # Post-process to score 0-100 and confidence 0-1
        if raw_score < 0:
            score = (raw_score + 1) / 2.0
        else:
            score = raw_score

        score = max(0.0, min(1.0, score))
        fake_score = score * 100.0

        # Confidence based on score distance from 0.5
        confidence = 1.0 - abs(score - 0.5) * 2.0
        confidence = max(0.0, min(1.0, confidence))

        return fake_score, confidence

    def _pytorch_inference(self, preprocessed: np.ndarray) -> float:
        """Run PyTorch model inference.

        Args:
            preprocessed: Preprocessed image (B, C, H, W)

        Returns:
            Raw score
        """
        if self._pytorch_model is None:
            raise ValueError("No PyTorch model available")

        with torch.no_grad():
            tensor = torch.from_numpy(preprocessed).float().to(self._device)
            output = self._pytorch_model(tensor)
            # Apply sigmoid to get probability
            score = torch.sigmoid(output).cpu().numpy().flatten()[0]
        return float(score)

    @abstractmethod
    def _analytical_method(self, image: np.ndarray) -> Tuple[float, float]:
        """Analytical method implementation.

        Args:
            image: Input image as numpy array

        Returns:
            Tuple of (score 0-100, confidence 0-1)
        """
        pass

    def analyze(self, image: np.ndarray, version: Optional[str] = None) -> SignalResult:
        """Analyze image using ML model or analytical method.

        Args:
            image: Input image as numpy array (H, W, C) uint8
            version: Optional model version

        Returns:
            SignalResult with score, confidence, and method
        """
        # Ensure image is numpy array
        if not isinstance(image, np.ndarray):
            image = np.array(image)

        # Ensure uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # Try ML model first (unless analytical-only)
        if not self._analytical_only:
            # Load model if not already loaded
            if self._session is None and self._pytorch_model is None:
                self.load_model(version)

            # Try ML inference (ONNX or PyTorch)
            if self._session is not None or self._pytorch_model is not None:
                try:
                    score, confidence = self._ml_inference(image)
                    return SignalResult(
                        score=score,
                        confidence=confidence,
                        method="ml"
                    )
                except Exception as e:
                    logger.warning(
                        f"ML inference failed for {self.signal_name}: {e}, "
                        "falling back to analytical"
                    )

        # Fallback to analytical method
        try:
            score, confidence = self._analytical_method(image)
            return SignalResult(
                score=score,
                confidence=confidence,
                method="analytical"
            )
        except Exception as e:
            logger.error(f"Analytical method failed for {self.signal_name}: {e}")
            # Return default low-confidence result
            return SignalResult(
                score=50.0,
                confidence=0.1,
                method="analytical"
            )

