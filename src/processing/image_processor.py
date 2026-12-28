"""Image detection workflow: load, detect, annotate, and save.

This module is independent of Streamlit and can be used from scripts, tests,
or the dashboard.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import IMAGE_FORMATS, Settings, load_settings
from src.detection.detector import Detection, DetectionResult, Detector
from src.detection.preprocessing import load_image, validate_frame
from src.exceptions import (
    ConfigurationError,
    FileHandlingError,
    ProcessingError,
    ValidationError,
)
from src.file_utils import safe_output_path, validate_input_file
from src.logging_utils import get_logger

logger = get_logger("processing.image_processor")

# BGR colours used for bounding boxes; colours repeat for classes beyond the palette.
_COLOR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (147, 69, 52),
    (255, 115, 100),
    (236, 24, 0),
    (255, 56, 132),
    (133, 0, 82),
    (255, 56, 203),
    (200, 149, 255),
    (199, 55, 255),
)


def validate_image_file(path: str | Path, settings: Settings | None = None) -> Path:
    """Validate an image input path against the configured image formats."""
    active = settings or load_settings()
    return validate_input_file(path, active.image_formats, kind="image")


def annotate_image(
    image: np.ndarray, detections: tuple[Detection, ...] | list[Detection]
) -> np.ndarray:
    """Return a copy of ``image`` with bounding boxes and labels drawn on it."""
    frame = validate_frame(image).copy()
    if not detections:
        return frame

    height, width = frame.shape[:2]
    thickness = max(1, round(min(height, width) / 300))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(height, width) / 1200.0)
    text_thickness = max(1, thickness - 1)
    line_type = cv2.LINE_AA

    for detection in detections:
        color = _COLOR_PALETTE[detection.class_id % len(_COLOR_PALETTE)]
        x1 = int(round(min(detection.x1, detection.x2)))
        y1 = int(round(min(detection.y1, detection.y2)))
        x2 = int(round(max(detection.x1, detection.x2)))
        y2 = int(round(max(detection.y1, detection.y2)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, line_type)

        text = f"{detection.label} {detection.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, text_thickness
        )
        text_y = y1 - 4
        if text_y - text_height - baseline < 0:
            text_y = min(y2 + text_height + baseline + 4, height - 1)
        text_x = max(0, min(x1, width - text_width - 1))
        box_top = max(0, text_y - text_height - baseline)
        cv2.rectangle(
            frame,
            (text_x, box_top),
            (min(width - 1, text_x + text_width + 2), min(height - 1, text_y + baseline)),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            text,
            (text_x + 1, text_y),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            line_type,
        )
    return frame


def save_image(image: np.ndarray, output_path: str | Path) -> Path:
    """Encode and write an image file. Raises FileHandlingError on write failure."""
    frame = validate_frame(image)
    path = Path(output_path)
    if path.is_dir():
        raise FileHandlingError(f"Cannot save image, path is a directory: {path}")
    suffix = path.suffix.lower()
    if not suffix:
        raise ValidationError(f"Output image path must include an extension: {path}")
    if suffix not in IMAGE_FORMATS:
        raise ValidationError(f"Unsupported output image extension {suffix!r}: {path}")
    success, encoded = cv2.imencode(suffix, frame)
    if not success:
        raise ProcessingError(f"Failed to encode image as {suffix}: {path}")
    try:
        path.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise FileHandlingError(f"Cannot save image: {path}") from exc
    return path


@lru_cache(maxsize=2)
def _create_detector(settings: Settings) -> Any:
    backend = getattr(settings, "detector_backend", "rf_detr")
    if backend == "rtdetr":
        from src.detection.rtdetr_detector import RTDetrDetector

        return RTDetrDetector(settings)
    return Detector(settings)


def get_detector(settings: Settings | None = None) -> Any:
    """Return a shared Detector for these settings so the model loads only once."""
    return _create_detector(settings or load_settings())


def process_image(
    image_path: str | Path,
    settings: Settings | None = None,
    *,
    detector: Detector | None = None,
    output_filename: str | None = None,
) -> DetectionResult:
    """Detect objects in one image and save an annotated copy.

    Steps: validate and load the image, run RF-DETR detection, draw bounding
    boxes and labels, and save the annotated image under
    ``settings.image_output_dir``. Returns the structured result with the
    saved annotated image path. Pass a shared ``detector`` when processing
    many images to avoid loading the model again.
    """
    if detector is not None:
        if settings is not None and settings != detector.settings:
            raise ConfigurationError("settings and detector must use the same configuration")
        active = detector.settings
    else:
        active = settings or load_settings()
    source = validate_image_file(image_path, active)
    frame = load_image(source, active)

    active_detector = detector or get_detector(active)
    result = active_detector.detect(frame, source_path=source)

    annotated = annotate_image(frame, result.detections)
    filename = output_filename or f"{source.stem}_annotated.jpg"
    output_path = safe_output_path(active.image_output_dir, filename)
    save_image(annotated, output_path)

    final_result = replace(result, annotated_image_path=output_path)
    logger.info(
        "Processed %s: %d detection(s), saved %s",
        source.name,
        final_result.total_detections,
        output_path,
    )
    return final_result
