"""Pydantic models for signal results and aggregation."""
from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    """Risk level enumeration."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNCERTAIN = "UNCERTAIN"


class Confidence(str, Enum):
    """Confidence level enumeration."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class SignalResult(BaseModel):
    """Result from a single signal analysis."""

    score: float = Field(ge=0, le=100, description="Fake score 0-100")
    confidence: float = Field(ge=0, le=1, description="Confidence 0-1")
    method: str = Field(description="Method used: 'ml' or 'analytical'")

    model_config = {"frozen": True}


class AggregatedResult(BaseModel):
    """Aggregated result from all signals."""

    fake_score: float = Field(ge=0, le=100, description="Aggregated fake score 0-100")
    risk_level: RiskLevel = Field(description="Risk level")
    confidence: Confidence = Field(description="Confidence level")
    uncertainty_flag: bool = Field(
        default=False,
        description="True if signals disagree significantly"
    )
    signals: Dict[str, SignalResult] = Field(
        description="Per-signal results"
    )
    model_versions: Dict[str, str] = Field(
        description="Model versions used for each signal"
    )

    model_config = {
        "protected_namespaces": (),
        "frozen": True
    }

