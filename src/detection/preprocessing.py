"""Image loading and validation helpers for detection.

RF-DETR already resizes, pads, and normalizes input in its own inference
pipeline. This module therefore does not resize, normalize, or convert colour
space beyond producing a valid 3-channel BGR ``uint8`` image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import Settings, load_settings
from src.exceptions import ValidationError
from src.file_utils import validate_input_file
from src.logging_utils import get_logger

logger = get_logger("detection.preprocessing")


def validate_frame(frame: Any) -> np.ndarray:
    """Validate an image frame and return it as a 3-channel BGR ``uint8`` array.

    Grayscale frames are expanded to BGR and BGRA frames are reduced to BGR.
    Raises ValidationError when the frame is not a usable image array.
    """
    if not isinstance(frame, np.ndarray):
        raise ValidationError(f"Image frame must be a numpy array, got {type(frame).__name__}")
    if frame.ndim not in (2, 3):
        raise ValidationError(f"Image frame must have 2 or 3 dimensions, got {frame.ndim}")
    height, width = frame.shape[:2]
    if height < 1 or width < 1:
        raise ValidationError(f"Image frame has invalid dimensions: {height}x{width}")
    if frame.dtype != np.uint8:
        raise ValidationError(f"Image frame must have dtype uint8, got {frame.dtype}")

    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    channels = frame.shape[2]
    if channels == 1:
        return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
    if channels == 3:
        return np.ascontiguousarray(frame)
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    raise ValidationError(f"Image frame must have 1, 3, or 4 channels, got {channels}")


def load_image(
    image_path: str | Path,
    settings: Settings | None = None,
) -> np.ndarray:
    """Load and validate an image file as a 3-channel BGR ``uint8`` array.

    The path is checked against the configured image formats. The file is read
    as bytes and decoded in memory, so non-ASCII Windows paths work correctly.
    Raises ValidationError for missing, unsupported, empty, or corrupted images.
    """
    active = settings or load_settings()
    path = validate_input_file(image_path, active.image_formats, kind="image")

    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValidationError(f"Cannot read image file: {path}") from exc

    buffer = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValidationError(f"Image is corrupted or cannot be decoded: {path}")

    frame = validate_frame(frame)
    logger.debug("Loaded image %s (%dx%d)", path.name, frame.shape[1], frame.shape[0])
    return frame


def preprocess_frame(
    frame: np.ndarray,
    image_size: int | None = None,
) -> np.ndarray:
    """Validate a frame for RF-DETR input and return it unchanged in colour and size.

    ``image_size`` is accepted for interface compatibility and is only checked
    for validity. RF-DETR resizes frames to its own input size, so this
    function does not resize or normalize.
    """
    if image_size is not None and (not isinstance(image_size, int) or image_size < 1):
        raise ValidationError(f"image_size must be a positive integer, got {image_size!r}")
    return validate_frame(frame)
