"""Webcam capture helpers for VisionTrack AI.

Provides a simple, CPU-friendly interface for reading frames from a webcam.
The webcam is opened on demand and released immediately after capture so it
does not hold the device between calls. RTSP streams are supported through
the same OpenCV VideoCapture interface.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.detection.preprocessing import validate_frame
from src.exceptions import ProcessingError, ValidationError
from src.logging_utils import get_logger

logger = get_logger("processing.webcam")


def capture_webcam_frame(
    device_index: int = 0,
    *,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Capture a single frame from a webcam and return it as a BGR array.

    Raises ProcessingError if the webcam cannot be opened or no frame is
    captured. Raises ValidationError for invalid parameters.
    """
    if isinstance(device_index, bool) or not isinstance(device_index, int):
        raise ValidationError(f"device_index must be an integer, got {device_index!r}")
    if device_index < 0:
        raise ValidationError(f"device_index must be non-negative, got {device_index}")

    capture = cv2.VideoCapture(device_index)
    if not capture.isOpened():
        capture.release()
        raise ProcessingError(f"Cannot open webcam at index {device_index}")

    if width is not None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    if height is not None:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise ProcessingError(f"Failed to capture frame from webcam {device_index}")
    return validate_frame(frame)


def open_video_source(source: str | int) -> cv2.VideoCapture:
    """Open a video source (webcam index, file path, or RTSP URL).

    Returns an opened VideoCapture. The caller is responsible for releasing it.
    Raises ProcessingError if the source cannot be opened.
    """
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ProcessingError(f"Cannot open video source: {source!r}")
    return capture


def read_frame(capture: cv2.VideoCapture) -> np.ndarray:
    """Read one validated frame from an opened capture."""
    ok, frame = capture.read()
    if not ok or frame is None:
        raise ProcessingError("Failed to read frame from video source")
    return validate_frame(frame)
