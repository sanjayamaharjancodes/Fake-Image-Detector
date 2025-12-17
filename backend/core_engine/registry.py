"""Model registry with versioning and SHA256 verification."""
import json
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class ModelRegistry:
    """Model registry manager with versioning."""

    def __init__(self, registry_root: Optional[Path] = None):
        """Initialize registry.

        Args:
            registry_root: Root path for registry (defaults to config)
        """
        self.registry_root = registry_root or config.registry_root
        self.registry_root.mkdir(parents=True, exist_ok=True)
        self.registry_yaml = self.registry_root / "registry.yaml"

    def get_model_path(self, signal: str, version: str) -> Path:
        """Get path to model file for a signal and version.

        Args:
            signal: Signal name (noise, frequency, resampling, physics)
            version: Version string (e.g., "v1.0.0")

        Returns:
            Path to model.onnx file
        """
        return self.registry_root / "image" / signal / version / "model.onnx"

    def get_model_dir(self, signal: str, version: str) -> Path:
        """Get model directory for a signal and version.

        Args:
            signal: Signal name
            version: Version string

        Returns:
            Path to model directory
        """
        return self.registry_root / "image" / signal / version

    def verify_sha256(self, model_path: Path, expected_hash: str) -> bool:
        """Verify SHA256 hash of model.

        Args:
            model_path: Path to model file
            expected_hash: Expected SHA256 hash

        Returns:
            True if hash matches
        """
        import hashlib

        if not model_path.exists():
            return False

        sha256_hash = hashlib.sha256()
        with open(model_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)

        computed_hash = sha256_hash.hexdigest()
        return computed_hash == expected_hash.lower()

    def list_versions(self, signal: str) -> List[str]:
        """List all versions for a signal.

        Args:
            signal: Signal name

        Returns:
            List of version strings
        """
        signal_dir = self.registry_root / "image" / signal
        if not signal_dir.exists():
            return []

        versions = []
        for item in signal_dir.iterdir():
            if item.is_dir() and item.name.startswith("v"):
                versions.append(item.name)

        return sorted(versions)

    def get_active_version(self, signal: str) -> Optional[str]:
        """Get active version for a signal.

        Args:
            signal: Signal name

        Returns:
            Active version string or None
        """
        signal_dir = self.registry_root / "image" / signal
        active_link = signal_dir / "active"

        if active_link.exists() and active_link.is_symlink():
            return active_link.readlink().name
        elif active_link.exists():
            # Not a symlink, read as file
            version = active_link.read_text().strip()
            return version if version else None

        # Check for v1.0.0 as default
        v1_path = signal_dir / "v1.0.0"
        if v1_path.exists():
            return "v1.0.0"

        return None

    def promote_version(self, signal: str, version: str) -> None:
        """Promote a version to active.

        Args:
            signal: Signal name
            version: Version to promote
        """
        signal_dir = self.registry_root / "image" / signal
        signal_dir.mkdir(parents=True, exist_ok=True)

        version_dir = signal_dir / version
        if not version_dir.exists():
            raise ValueError(f"Version {version} does not exist for signal {signal}")

        active_link = signal_dir / "active"
        if active_link.exists():
            active_link.unlink()

        active_link.symlink_to(version)
        logger.info(f"Promoted {signal} to version {version}")

    def rollback_version(self, signal: str, version: str) -> None:
        """Rollback to a previous version.

        Args:
            signal: Signal name
            version: Version to rollback to
        """
        self.promote_version(signal, version)
        logger.info(f"Rolled back {signal} to version {version}")

    def is_analytical_only(self, signal: str, version: str) -> bool:
        """Check if signal is analytical-only (no ML model).

        Args:
            signal: Signal name
            version: Version string

        Returns:
            True if analytical-only flag exists
        """
        model_dir = self.get_model_dir(signal, version)
        flag_file = model_dir / "analytical_only.json"
        return flag_file.exists()

    def get_sha256_hash(self, signal: str, version: str) -> Optional[str]:
        """Get SHA256 hash for a model version.

        Args:
            signal: Signal name
            version: Version string

        Returns:
            SHA256 hash or None if not found
        """
        model_dir = self.get_model_dir(signal, version)
        hash_file = model_dir / "sha256.txt"

        if hash_file.exists():
            return hash_file.read_text().strip()
        return None

    def load_registry_metadata(self) -> Dict:
        """Load registry metadata from YAML.

        Returns:
            Registry metadata dictionary
        """
        if not self.registry_yaml.exists():
            return {}

        try:
            with open(self.registry_yaml, "r") as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"Failed to load registry metadata: {e}")
            return {}

    def save_registry_metadata(self, metadata: Dict) -> None:
        """Save registry metadata to YAML.

        Args:
            metadata: Metadata dictionary
        """
        with open(self.registry_yaml, "w") as f:
            yaml.dump(metadata, f, default_flow_style=False)

