"""Configuration management for the forensic platform."""
import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field


class Config(BaseModel):
    """Application configuration."""

    # Paths
    registry_root: Path = Field(
        default=Path("/opt/forensic-models"),
        description="Root path for model registry"
    )
    drift_root: Path = Field(
        default=Path("/opt/forensic-drift"),
        description="Root path for drift statistics"
    )
    audit_root: Path = Field(
        default=Path("/opt/forensic-audit"),
        description="Root path for audit logs"
    )
    datasets_root: Path = Field(
        default=Path("/opt/forensic-datasets"),
        description="Root path for datasets"
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_token: str = Field(
        default_factory=lambda: os.getenv("API_TOKEN", "default-token-change-in-production"),
        description="API authentication token"
    )
    rate_limit_per_minute: int = Field(
        default=100,
        description="Rate limit per minute per token"
    )

    # Model Configuration
    engine_version: str = Field(default="1.0.0", description="Engine version")
    default_model_version: str = Field(default="v1.0.0", description="Default model version")

    # Drift Detection
    drift_ks_threshold: float = Field(default=0.1, description="KS test threshold")
    drift_psi_threshold: float = Field(default=0.1, description="PSI threshold")
    drift_check_interval: int = Field(
        default=100,
        description="Number of inferences between drift checks"
    )

    # Training
    training_batch_size: int = Field(default=32, description="Training batch size")
    training_epochs: int = Field(default=10, description="Training epochs")
    training_learning_rate: float = Field(default=1e-4, description="Learning rate")
    training_seed: int = Field(default=42, description="Random seed for reproducibility")

    # Logging
    log_level: str = Field(default="INFO", description="Log level")
    log_format: str = Field(default="json", description="Log format (json or text)")

    class Config:
        """Pydantic config."""
        env_prefix = "FORENSIC_"
        case_sensitive = False


def get_config() -> Config:
    """Get application configuration."""
    return Config()


# Global config instance
config = get_config()

