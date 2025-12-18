"""DuckDB storage for drift statistics."""
import duckdb
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class DriftStorage:
    """DuckDB storage for drift statistics."""

    def __init__(self, drift_root: Optional[Path] = None):
        """Initialize drift storage.

        Args:
            drift_root: Root path for drift database (defaults to config)
        """
        self.drift_root = drift_root or config.drift_root
        self.drift_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.drift_root / "drift.db"

        self.conn = duckdb.connect(str(self.db_path))
        self._init_tables()
        self._seed_data()

    def _init_tables(self) -> None:
        """Initialize database tables."""
        # Input drift table - use SEQUENCE for auto-increment
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS input_drift_seq START 1
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS input_drift (
                id INTEGER DEFAULT nextval('input_drift_seq') PRIMARY KEY,
                timestamp TEXT NOT NULL,
                ks_statistic REAL,
                ks_pvalue REAL,
                psi REAL,
                is_seed INTEGER DEFAULT 0
            )
        """)

        # Score drift table
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS score_drift_seq START 1
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS score_drift (
                id INTEGER DEFAULT nextval('score_drift_seq') PRIMARY KEY,
                timestamp TEXT NOT NULL,
                signal_name TEXT NOT NULL,
                psi REAL,
                is_seed INTEGER DEFAULT 0
            )
        """)

        # Feature drift table
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS feature_drift_seq START 1
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS feature_drift (
                id INTEGER DEFAULT nextval('feature_drift_seq') PRIMARY KEY,
                timestamp TEXT NOT NULL,
                signal_name TEXT NOT NULL,
                mmd REAL,
                is_seed INTEGER DEFAULT 0
            )
        """)

        self.conn.commit()
        logger.info(f"Initialized drift database: {self.db_path}")

    def _seed_data(self) -> None:
        """Seed database with synthetic baseline data."""
        # Check if seed data already exists
        result = self.conn.execute(
            "SELECT COUNT(*) FROM input_drift WHERE is_seed = 1"
        ).fetchone()

        if result[0] > 0:
            logger.info("Seed data already exists, skipping")
            return

        logger.info("Seeding drift database with synthetic baseline data")

        # Generate synthetic baseline distributions
        np.random.seed(config.training_seed)

        # Input distribution (normal)
        input_baseline = np.random.normal(128, 30, 1000)

        # Score distributions (fake scores 0-100)
        score_baselines = {
            "noise": np.random.normal(50, 15, 1000),
            "frequency": np.random.normal(45, 12, 1000),
            "resampling": np.random.normal(40, 10, 1000),
            "physics": np.random.normal(35, 8, 1000),
        }

        # Feature embeddings (random vectors)
        feature_baselines = {
            "noise": np.random.randn(1000, 64),
            "frequency": np.random.randn(1000, 64),
            "resampling": np.random.randn(1000, 64),
            "physics": np.random.randn(1000, 64),
        }

        from datetime import datetime
        timestamp = datetime.utcnow().isoformat()

        # Insert seed data
        # Input drift
        self.conn.execute("""
            INSERT INTO input_drift (timestamp, ks_statistic, ks_pvalue, psi, is_seed)
            VALUES (?, ?, ?, ?, ?)
        """, (timestamp, 0.0, 1.0, 0.0, 1))

        # Score drift
        for signal_name, scores in score_baselines.items():
            self.conn.execute("""
                INSERT INTO score_drift (timestamp, signal_name, psi, is_seed)
                VALUES (?, ?, ?, ?)
            """, (timestamp, signal_name, 0.0, 1))

        # Feature drift
        for signal_name, features in feature_baselines.items():
            self.conn.execute("""
                INSERT INTO feature_drift (timestamp, signal_name, mmd, is_seed)
                VALUES (?, ?, ?, ?)
            """, (timestamp, signal_name, 0.0, 1))

        self.conn.commit()
        logger.info("Seeded drift database with synthetic baseline data")

    def log_input_drift(
        self,
        ks_statistic: float,
        ks_pvalue: float,
        psi: float
    ) -> None:
        """Log input distribution drift.

        Args:
            ks_statistic: KS test statistic
            ks_pvalue: KS test p-value
            psi: PSI value
        """
        from datetime import datetime
        timestamp = datetime.utcnow().isoformat()

        self.conn.execute("""
            INSERT INTO input_drift (timestamp, ks_statistic, ks_pvalue, psi)
            VALUES (?, ?, ?, ?)
        """, (timestamp, ks_statistic, ks_pvalue, psi))

        self.conn.commit()

    def log_score_drift(
        self,
        signal_name: str,
        psi: float
    ) -> None:
        """Log score distribution drift.

        Args:
            signal_name: Signal name
            psi: PSI value
        """
        from datetime import datetime
        timestamp = datetime.utcnow().isoformat()

        self.conn.execute("""
            INSERT INTO score_drift (timestamp, signal_name, psi)
            VALUES (?, ?, ?)
        """, (timestamp, signal_name, psi))

        self.conn.commit()

    def log_feature_drift(
        self,
        signal_name: str,
        mmd: float
    ) -> None:
        """Log feature embedding drift.

        Args:
            signal_name: Signal name
            mmd: MMD value
        """
        from datetime import datetime
        timestamp = datetime.utcnow().isoformat()

        self.conn.execute("""
            INSERT INTO feature_drift (timestamp, signal_name, mmd)
            VALUES (?, ?, ?)
        """, (timestamp, signal_name, mmd))

        self.conn.commit()

    def get_baseline_inputs(self, limit: int = 1000) -> np.ndarray:
        """Get baseline input distribution (excluding seed data).

        Args:
            limit: Maximum number of samples

        Returns:
            Baseline input samples
        """
        result = self.conn.execute("""
            SELECT ks_statistic FROM input_drift
            WHERE is_seed = 0
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()

        if not result:
            # Fallback to seed data
            result = self.conn.execute("""
                SELECT ks_statistic FROM input_drift
                WHERE is_seed = 1
                LIMIT ?
            """, (limit,)).fetchall()

        return np.array([r[0] for r in result])

    def get_baseline_scores(
        self,
        signal_name: str,
        limit: int = 1000
    ) -> np.ndarray:
        """Get baseline score distribution (excluding seed data).

        Args:
            signal_name: Signal name
            limit: Maximum number of samples

        Returns:
            Baseline score samples
        """
        result = self.conn.execute("""
            SELECT psi FROM score_drift
            WHERE signal_name = ? AND is_seed = 0
            ORDER BY timestamp DESC
            LIMIT ?
        """, (signal_name, limit)).fetchall()

        if not result:
            # Fallback to seed data
            result = self.conn.execute("""
                SELECT psi FROM score_drift
                WHERE signal_name = ? AND is_seed = 1
                LIMIT ?
            """, (signal_name, limit)).fetchall()

        return np.array([r[0] for r in result])

    def close(self) -> None:
        """Close database connection."""
        self.conn.close()

