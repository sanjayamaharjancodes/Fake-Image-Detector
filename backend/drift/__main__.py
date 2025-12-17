"""Drift detector entry point."""
from backend.drift.detector import DriftDetector
import time

if __name__ == "__main__":
    detector = DriftDetector()
    detector.start()
    
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        detector.stop()

