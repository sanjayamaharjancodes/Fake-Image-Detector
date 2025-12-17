"""Evidence analysis endpoint."""
import io
import uuid
from typing import List

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends
from PIL import Image

from backend.audit.logger import AuditLogger
from backend.api.auth import verify_token
from backend.api.schemas import EvidenceResponse
from backend.core_engine.aggregator import ScoreAggregator
from backend.core_engine.registry import ModelRegistry
from backend.core_engine.signals import (
    FrequencySignal,
    NoiseSignal,
    PhysicsSignal,
    ResamplingSignal,
)
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)

router = APIRouter()

# Initialize components
registry = ModelRegistry()
aggregator = ScoreAggregator(registry)
audit_logger = AuditLogger()

# Initialize signals
signals = {
    "noise": NoiseSignal(registry),
    "frequency": FrequencySignal(registry),
    "resampling": ResamplingSignal(registry),
    "physics": PhysicsSignal(registry),
}


def process_image(image_bytes: bytes) -> np.ndarray:
    """Process image bytes to numpy array.

    Args:
        image_bytes: Image bytes

    Returns:
        Image as numpy array (H, W, C) uint8

    Raises:
        HTTPException: If image processing fails
    """
    try:
        # Load image
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

        # Convert to numpy array
        image_array = np.array(image, dtype=np.uint8)

        return image_array
    except Exception as e:
        logger.error(f"Failed to process image: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image format: {str(e)}"
        )


def analyze_image(image_array: np.ndarray) -> EvidenceResponse:
    """Analyze image with all signals.

    Args:
        image_array: Image as numpy array

    Returns:
        EvidenceResponse with analysis results
    """
    # Run all signals
    signal_results = {}
    for signal_name, signal in signals.items():
        try:
            result = signal.analyze(image_array)
            signal_results[signal_name] = result
        except Exception as e:
            logger.error(f"Signal {signal_name} failed: {e}")
            # Use default low-confidence result
            from backend.core_engine.models import SignalResult
            signal_results[signal_name] = SignalResult(
                score=50.0,
                confidence=0.1,
                method="analytical"
            )

    # Aggregate results
    aggregated = aggregator.aggregate(signal_results, config.engine_version)

    # Convert to response format
    signals_dict = {
        name: {
            "score": sig.score,
            "confidence": sig.confidence
        }
        for name, sig in aggregated.signals.items()
    }

    return EvidenceResponse(
        fake_score=aggregated.fake_score,
        risk_level=aggregated.risk_level.value,
        confidence=aggregated.confidence.value,
        uncertainty_flag=aggregated.uncertainty_flag,
        signals=signals_dict,
        model_versions=aggregated.model_versions,
        engine_version=config.engine_version,
        analysis_id=str(uuid.uuid4())
    )


@router.post("/v1/evidence", response_model=EvidenceResponse)
async def analyze_evidence(
    image: UploadFile = File(...),
    token: str = Depends(verify_token)
) -> EvidenceResponse:
    """Analyze single image for fake content.

    Args:
        image: Uploaded image file
        token: Authentication token

    Returns:
        EvidenceResponse with analysis results
    """
    # Read image bytes
    image_bytes = await image.read()

    # Process image
    image_array = process_image(image_bytes)

    # Analyze
    result = analyze_image(image_array)

    # Audit log (re-aggregate for audit)
    input_hash = AuditLogger.compute_image_hash(image_bytes)
    signal_results = {
        name: signals[name].analyze(image_array) for name in signals.keys()
    }
    aggregated_for_audit = aggregator.aggregate(signal_results, config.engine_version)
    audit_logger.log_analysis(
        analysis_id=result.analysis_id,
        engine_version=result.engine_version,
        result=aggregated_for_audit,
        input_hash=input_hash,
        endpoint="/v1/evidence"
    )

    return result


@router.post("/v1/evidence/batch", response_model=List[EvidenceResponse])
async def analyze_batch(
    images: List[UploadFile] = File(...),
    token: str = Depends(verify_token)
) -> List[EvidenceResponse]:
    """Analyze batch of images.

    Args:
        images: List of uploaded image files
        token: Authentication token

    Returns:
        List of EvidenceResponse
    """
    results = []

    for image in images:
        try:
            # Read image bytes
            image_bytes = await image.read()

            # Process image
            image_array = process_image(image_bytes)

            # Analyze
            result = analyze_image(image_array)
            results.append(result)

            # Audit log
            input_hash = AuditLogger.compute_image_hash(image_bytes)
            signal_results = {
                name: signals[name].analyze(image_array) for name in signals.keys()
            }
            aggregated_for_audit = aggregator.aggregate(signal_results, config.engine_version)
            audit_logger.log_analysis(
                analysis_id=result.analysis_id,
                engine_version=result.engine_version,
                result=aggregated_for_audit,
                input_hash=input_hash,
                endpoint="/v1/evidence/batch"
            )

        except Exception as e:
            logger.error(f"Failed to process image {image.filename}: {e}")
            # Continue with other images
            continue

    return results

