"""Object detection package."""

from src.detection.detector import (
    Detection,
    DetectionResult,
    Detector,
    ProcessingStatus,
)
from src.detection.preprocessing import load_image, preprocess_frame, validate_frame

__all__ = [
    "Detection",
    "DetectionResult",
    "Detector",
    "ProcessingStatus",
    "load_image",
    "preprocess_frame",
    "validate_frame",
]
