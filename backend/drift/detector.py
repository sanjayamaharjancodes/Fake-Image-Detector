"""Drift detection logic with non-blocking background monitoring."""
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from backend.drift.stats import (
    kolmogorov_smirnov_test,
    maximum_mean_discrepancy,
    population_stability_index,
)
from backend.drift.storage import DriftStorage
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class DriftDetector:
    """Non-blocking drift detector."""

    def __init__(self, storage: Optional[DriftStorage] = None):
        """Initialize drift detector.

        Args:
            storage: Drift storage instance
        """
        self.storage = storage or DriftStorage()
        self.input_buffer: Deque[float] = deque(maxlen=1000)
        self.score_buffers: Dict[str, Deque[float]] = {
            signal: deque(maxlen=1000)
            for signal in ["noise", "frequency", "resampling", "physics"]
        }
        self.feature_buffers: Dict[str, Deque[np.ndarray]] = {
            signal: deque(maxlen=100)
            for signal in ["noise", "frequency", "resampling", "physics"]
        }

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._check_count = 0

    def record_input(self, value: float) -> None:
        """Record input value (non-blocking).

        Args:
            value: Input value (e.g., pixel intensity)
        """
        self.input_buffer.append(value)

    def record_score(self, signal_name: str, score: float) -> None:
        """Record signal score (non-blocking).

        Args:
            signal_name: Signal name
            score: Score value
        """
        if signal_name in self.score_buffers:
            self.score_buffers[signal_name].append(score)

    def record_features(
        self,
        signal_name: str,
        features: np.ndarray
    ) -> None:
        """Record feature embeddings (non-blocking).

        Args:
            signal_name: Signal name
            features: Feature vector
        """
        if signal_name in self.feature_buffers:
            self.feature_buffers[signal_name].append(features)

    def _check_drift(self) -> None:
        """Check for drift (runs in background thread)."""
        self._check_count += 1

        # Only check every N inferences
        if self._check_count < config.drift_check_interval:
            return

        self._check_count = 0

        try:
            # Check input drift
            if len(self.input_buffer) >= 100:
                current_inputs = np.array(list(self.input_buffer))
                baseline_inputs = self.storage.get_baseline_inputs()

                if len(baseline_inputs) > 0:
                    ks_stat, ks_pval = kolmogorov_smirnov_test(
                        baseline_inputs,
                        current_inputs
                    )
                    psi = population_stability_index(
                        baseline_inputs,
                        current_inputs
                    )

                    # Log if drift detected
                    if ks_stat > config.drift_ks_threshold or psi > config.drift_psi_threshold:
                        logger.warning(
                            f"Input drift detected: KS={ks_stat:.3f}, PSI={psi:.3f}"
                        )

                    self.storage.log_input_drift(ks_stat, ks_pval, psi)

            # Check score drift for each signal
            for signal_name, score_buffer in self.score_buffers.items():
                if len(score_buffer) >= 100:
                    current_scores = np.array(list(score_buffer))
                    baseline_scores = self.storage.get_baseline_scores(signal_name)

                    if len(baseline_scores) > 0:
                        psi = population_stability_index(
                            baseline_scores,
                            current_scores
                        )

                        if psi > config.drift_psi_threshold:
                            logger.warning(
                                f"Score drift detected for {signal_name}: PSI={psi:.3f}"
                            )

                        self.storage.log_score_drift(signal_name, psi)

            # Check feature drift for each signal
            for signal_name, feature_buffer in self.feature_buffers.items():
                if len(feature_buffer) >= 50:
                    current_features = np.array(list(feature_buffer))
                    # For MMD, we'd need baseline features stored
                    # For now, skip feature drift (can be enhanced later)
                    pass

        except Exception as e:
            logger.error(f"Error in drift detection: {e}")

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while self._running:
            self._check_drift()
            time.sleep(1.0)  # Check every second

    def start(self) -> None:
        """Start background drift monitoring."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info("Started drift detection monitoring")

    def stop(self) -> None:
        """Stop background drift monitoring."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("Stopped drift detection monitoring")

