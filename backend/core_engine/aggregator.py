"""Score aggregation with calibration and uncertainty detection."""
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from backend.core_engine.models import AggregatedResult, Confidence, RiskLevel, SignalResult
from backend.core_engine.registry import ModelRegistry
from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class ScoreAggregator:
    """Aggregates signal scores with calibration and uncertainty detection."""

    # Historical reliability weights (can be updated based on performance)
    SIGNAL_RELIABILITY = {
        "noise": 0.9,
        "frequency": 0.85,
        "resampling": 0.8,
        "physics": 0.75,  # Lower for physics (may be analytical-only)
    }

    def __init__(self, registry: Optional[ModelRegistry] = None):
        """Initialize aggregator.

        Args:
            registry: Model registry instance
        """
        self.registry = registry or ModelRegistry()

    def load_calibration(self, signal: str, version: str) -> Optional[Dict]:
        """Load calibration parameters for a signal.

        Args:
            signal: Signal name
            version: Model version

        Returns:
            Calibration dictionary or None
        """
        model_dir = self.registry.get_model_dir(signal, version)
        calibration_file = model_dir / "calibration.json"

        if not calibration_file.exists():
            return None

        try:
            with open(calibration_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load calibration for {signal}: {e}")
            return None

    def apply_calibration(
        self,
        score: float,
        calibration: Dict,
        signal: str
    ) -> float:
        """Apply calibration to a score.

        Args:
            score: Raw score 0-100
            calibration: Calibration parameters
            signal: Signal name (for logging)

        Returns:
            Calibrated score 0-100
        """
        if calibration is None:
            return score

        calib_type = calibration.get("type", "platt")

        if calib_type == "platt":
            # Platt scaling: P(y=1|x) = 1 / (1 + exp(A * f(x) + B))
            # For score calibration: calibrated = sigmoid(A * score + B)
            A = calibration.get("A", 1.0)
            B = calibration.get("B", 0.0)
            # Convert score to [0, 1] range
            score_norm = score / 100.0
            calibrated = 1.0 / (1.0 + np.exp(-(A * score_norm + B)))
            return calibrated * 100.0

        elif calib_type == "isotonic":
            # Isotonic regression mapping
            # Use piecewise linear mapping
            mapping = calibration.get("mapping", [])
            if not mapping:
                return score

            # Find closest points and interpolate
            score_norm = score / 100.0
            for i in range(len(mapping) - 1):
                if mapping[i][0] <= score_norm <= mapping[i+1][0]:
                    x0, y0 = mapping[i]
                    x1, y1 = mapping[i+1]
                    if x1 != x0:
                        calibrated = y0 + (y1 - y0) * (score_norm - x0) / (x1 - x0)
                    else:
                        calibrated = y0
                    return calibrated * 100.0

            # Out of range, use closest endpoint
            if score_norm < mapping[0][0]:
                return mapping[0][1] * 100.0
            else:
                return mapping[-1][1] * 100.0

        else:
            logger.warning(f"Unknown calibration type: {calib_type}")
            return score

    def aggregate(
        self,
        signal_results: Dict[str, SignalResult],
        engine_version: str = "1.0.0"
    ) -> AggregatedResult:
        """Aggregate signal results into final fake score.

        Args:
            signal_results: Dictionary of signal name to SignalResult
            engine_version: Engine version

        Returns:
            AggregatedResult with fake_score, risk_level, confidence, etc.
        """
        if not signal_results:
            raise ValueError("No signal results provided")

        # Get model versions for each signal
        model_versions = {}
        calibrated_scores = {}
        weights = {}
        analytical_signals = []

        for signal_name, result in signal_results.items():
            # Get active version
            version = self.registry.get_active_version(signal_name)
            if version:
                model_versions[signal_name] = version
            else:
                model_versions[signal_name] = "unknown"

            # Check if analytical-only
            is_analytical = (
                result.method == "analytical" or
                (version and self.registry.is_analytical_only(signal_name, version))
            )

            if is_analytical:
                analytical_signals.append(signal_name)
                # Use lower reliability for analytical-only signals
                reliability = self.SIGNAL_RELIABILITY.get(signal_name, 0.7) * 0.7
            else:
                reliability = self.SIGNAL_RELIABILITY.get(signal_name, 0.8)

            # Load calibration
            calibration = None
            if version and not is_analytical:
                calibration = self.load_calibration(signal_name, version)

            # Apply calibration
            if calibration:
                calibrated_score = self.apply_calibration(
                    result.score,
                    calibration,
                    signal_name
                )
            else:
                calibrated_score = result.score

            calibrated_scores[signal_name] = calibrated_score

            # Calculate weight: confidence × reliability
            weight = result.confidence * reliability
            weights[signal_name] = weight

        # Weighted sum of calibrated scores
        total_weight = sum(weights.values())
        if total_weight > 0:
            fake_score = sum(
                calibrated_scores[s] * weights[s] for s in signal_results.keys()
            ) / total_weight
        else:
            # Fallback if all weights are zero
            fake_score = np.mean(list(calibrated_scores.values()))

        # Clamp to [0, 100]
        fake_score = max(0.0, min(100.0, fake_score))

        # Calculate uncertainty flag (signals disagree significantly)
        if len(calibrated_scores) > 1:
            score_std = np.std(list(calibrated_scores.values()))
            score_mean = np.mean(list(calibrated_scores.values()))

            # High variance relative to mean indicates disagreement
            if score_mean > 0:
                cv = score_std / score_mean  # Coefficient of variation
                uncertainty_flag = cv > 0.3  # 30% variation threshold
            else:
                uncertainty_flag = score_std > 20.0  # Absolute threshold
        else:
            uncertainty_flag = False

        # Adjust uncertainty for analytical-only signals
        # Don't penalize uncertainty if physics is analytical-only
        if "physics" in analytical_signals and len(analytical_signals) == 1:
            # Only physics is analytical, reduce uncertainty threshold
            if len(calibrated_scores) > 1:
                # Recalculate without physics
                other_scores = {
                    k: v for k, v in calibrated_scores.items()
                    if k != "physics"
                }
                if len(other_scores) > 1:
                    other_std = np.std(list(other_scores.values()))
                    other_mean = np.mean(list(other_scores.values()))
                    if other_mean > 0:
                        other_cv = other_std / other_mean
                        uncertainty_flag = other_cv > 0.3
                    else:
                        uncertainty_flag = other_std > 20.0

        # Calculate overall confidence
        avg_confidence = np.mean([r.confidence for r in signal_results.values()])

        # Adjust confidence based on uncertainty
        if uncertainty_flag:
            avg_confidence *= 0.7  # Reduce confidence if uncertain

        # Map to confidence level
        if avg_confidence >= 0.7:
            confidence_level = Confidence.HIGH
        elif avg_confidence >= 0.4:
            confidence_level = Confidence.MEDIUM
        else:
            confidence_level = Confidence.LOW

        # Determine risk level
        # Only mark as UNCERTAIN if uncertainty AND score is in middle range
        # Low scores with uncertainty are still LOW risk (just less confident)
        # High scores with uncertainty are still HIGH risk (just less confident)
        if uncertainty_flag and 30 <= fake_score <= 60:
            risk_level = RiskLevel.UNCERTAIN
        elif fake_score >= 70:
            risk_level = RiskLevel.HIGH
        elif fake_score >= 40:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW

        return AggregatedResult(
            fake_score=fake_score,
            risk_level=risk_level,
            confidence=confidence_level,
            uncertainty_flag=uncertainty_flag,
            signals=signal_results,
            model_versions=model_versions
        )

