"""SQLite audit logging for all analyses."""
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from backend.core_engine.models import AggregatedResult
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class AuditLogger:
    """SQLite-based audit logger."""

    def __init__(self, audit_root: Optional[Path] = None):
        """Initialize audit logger.

        Args:
            audit_root: Root path for audit database (defaults to config)
        """
        self.audit_root = audit_root or config.audit_root
        self.audit_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.audit_root / "audit.db"
        self.json_log_path = self.audit_root / "audit.jsonl"

        self._init_database()

    def _init_database(self) -> None:
        """Initialize SQLite database schema."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                engine_version TEXT NOT NULL,
                model_versions TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                fake_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                confidence TEXT NOT NULL,
                uncertainty_flag INTEGER NOT NULL,
                user_id TEXT,
                ip_address TEXT,
                endpoint TEXT
            )
        """)

        # Create index on timestamp for faster queries
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp
            ON analyses(timestamp)
        """)

        conn.commit()
        conn.close()
        logger.info(f"Initialized audit database: {self.db_path}")

    def log_analysis(
        self,
        analysis_id: str,
        engine_version: str,
        result: AggregatedResult,
        input_hash: str,
        user_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        endpoint: Optional[str] = None
    ) -> None:
        """Log an analysis result.

        Args:
            analysis_id: Unique analysis ID
            engine_version: Engine version
            result: AggregatedResult
            input_hash: SHA256 hash of input image
            user_id: Optional user ID
            ip_address: Optional IP address
            endpoint: Optional API endpoint
        """
        # SQLite entry
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO analyses (
                analysis_id, engine_version, model_versions, timestamp,
                input_hash, fake_score, risk_level, confidence,
                uncertainty_flag, user_id, ip_address, endpoint
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis_id,
            engine_version,
            json.dumps(result.model_versions),
            datetime.utcnow().isoformat(),
            input_hash,
            result.fake_score,
            result.risk_level.value,
            result.confidence.value,
            1 if result.uncertainty_flag else 0,
            user_id,
            ip_address,
            endpoint
        ))

        conn.commit()
        conn.close()

        # JSON log entry
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "analysis_id": analysis_id,
            "engine_version": engine_version,
            "model_versions": result.model_versions,
            "input_hash": input_hash,
            "fake_score": result.fake_score,
            "risk_level": result.risk_level.value,
            "confidence": result.confidence.value,
            "uncertainty_flag": result.uncertainty_flag,
            "signals": {
                name: {
                    "score": sig.score,
                    "confidence": sig.confidence,
                    "method": sig.method
                }
                for name, sig in result.signals.items()
            },
            "user_id": user_id,
            "ip_address": ip_address,
            "endpoint": endpoint
        }

        with open(self.json_log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        logger.debug(f"Logged analysis: {analysis_id}")

    @staticmethod
    def compute_image_hash(image_bytes: bytes) -> str:
        """Compute SHA256 hash of image.

        Args:
            image_bytes: Image bytes

        Returns:
            SHA256 hash hex string
        """
        return hashlib.sha256(image_bytes).hexdigest()

