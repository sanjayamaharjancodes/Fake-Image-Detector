"""Pydantic schemas for API requests and responses."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceRequest(BaseModel):
    """Single image evidence request (for batch)."""

    image_data: bytes = Field(description="Image bytes")
    filename: Optional[str] = Field(None, description="Original filename")


class EvidenceResponse(BaseModel):
    """Evidence analysis response."""

    fake_score: float = Field(ge=0, le=100, description="Fake score 0-100")
    risk_level: str = Field(description="Risk level: LOW, MEDIUM, HIGH, UNCERTAIN")
    confidence: str = Field(description="Confidence: LOW, MEDIUM, HIGH")
    uncertainty_flag: bool = Field(description="True if signals disagree")
    signals: Dict[str, Dict[str, float]] = Field(
        description="Per-signal results with score and confidence"
    )
    model_versions: Dict[str, str] = Field(description="Model versions used")
    engine_version: str = Field(description="Engine version")
    analysis_id: str = Field(description="Unique analysis ID")


class BatchEvidenceResponse(BaseModel):
    """Batch evidence analysis response."""

    results: List[EvidenceResponse] = Field(description="List of analysis results")
    total: int = Field(description="Total number of analyses")

