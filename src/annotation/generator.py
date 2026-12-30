"""Generate structured annotations from detector predictions.

The generator runs a detector over a video (or a set of frames) and writes a
ground-truth-style JSON file. Each annotation records the frame number,
timestamp, class label, bounding box, confidence, tracking ID (when available),
model name/version, and annotation source.

AI-generated pseudo-labels are stored with ``annotation_source="ai_pseudo_label"``
so they can never be confused with human-verified ground truth.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import Settings, load_settings
from src.detection.detector import DetectionResult, Detector
from src.detection.preprocessing import validate_frame
from src.exceptions import ProcessingError, ValidationError
from src.file_utils import safe_output_path
from src.logging_utils import get_logger

logger = get_logger("annotation.generator")

ANNOTATION_SCHEMA_VERSION = "1.0"
ANNOTATION_SOURCE_AI = "ai_pseudo_label"
ANNOTATION_SOURCE_REFINED = "ai_refined"


@dataclass(frozen=True)
class AnnotationRecord:
    """One generated annotation for a single object in one frame."""

    frame_index: int
    timestamp: float
    label: str
    box: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None
    model_name: str = ""
    model_version: str = ""
    annotation_source: str = ANNOTATION_SOURCE_AI
    visibility: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.track_id if self.track_id is not None else -1,
            "label": self.label,
            "box": [self.box[0], self.box[1], self.box[2], self.box[3]],
            "confidence": self.confidence,
            "track_id": self.track_id,
            "visibility": self.visibility,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "annotation_source": self.annotation_source,
        }


@dataclass
class AnnotationGenerationResult:
    """Result of generating annotations for one video or image sequence."""

    output_path: Path | None = None
    frames_processed: int = 0
    total_annotations: int = 0
    model_name: str = ""
    annotation_source: str = ANNOTATION_SOURCE_AI
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "frames_processed": self.frames_processed,
            "total_annotations": self.total_annotations,
            "model_name": self.model_name,
            "annotation_source": self.annotation_source,
            "warnings": list(self.warnings),
        }


def _frame_timestamp(frame_index: int, fps: float) -> float:
    if fps <= 0:
        return float(frame_index)
    return round(frame_index / fps, 6)


def _visibility_for_box(box: tuple[float, float, float, float], width: int, height: int) -> str:
    """Estimate a coarse visibility status for a box."""
    x1, y1, x2, y2 = box
    if x1 <= 0 or y1 <= 0 or x2 >= width - 1 or y2 >= height - 1:
        return "partial"
    area = (x2 - x1) * (y2 - y1)
    if area < 32 * 32:
        return "small"
    return "visible"


def generate_annotations_from_frames(
    frames: list[Any],
    detector: Detector,
    *,
    fps: float = 30.0,
    width: int | None = None,
    height: int | None = None,
    model_version: str = "",
    annotation_source: str = ANNOTATION_SOURCE_AI,
    track_ids: list[list[int]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Run detection on a list of BGR frames and return (frame_dicts, total).

    ``frames`` may be numpy arrays or file paths. Each frame produces one
    entry with ``frame_index``, ``timestamp`` and ``annotations``.

    ``track_ids`` is an optional parallel list: track_ids[i] is a list of
    track IDs aligned with the detections of frame i. When omitted, track_id
    is left as None.
    """
    frame_dicts: list[dict[str, Any]] = []
    total_annotations = 0

    for frame_index, frame in enumerate(frames):
        if isinstance(frame, (str, Path)):
            import cv2 as _cv2

            loaded = _cv2.imread(str(frame), _cv2.IMREAD_COLOR)
            if loaded is None:
                raise ValidationError(f"Cannot read frame image: {frame}")
            frame = loaded
        valid = validate_frame(frame)
        frame_height, frame_width = valid.shape[:2]
        if width is None:
            width = frame_width
        if height is None:
            height = frame_height

        result: DetectionResult = detector.detect(valid)
        frame_track_ids = None
        if track_ids is not None and frame_index < len(track_ids):
            frame_track_ids = track_ids[frame_index]

        annotations: list[dict[str, Any]] = []
        for det_index, detection in enumerate(result.detections):
            box = (
                float(detection.x1),
                float(detection.y1),
                float(detection.x2),
                float(detection.y2),
            )
            assigned_track_id = None
            if frame_track_ids is not None and det_index < len(frame_track_ids):
                assigned_track_id = frame_track_ids[det_index]
            record = AnnotationRecord(
                frame_index=frame_index,
                timestamp=_frame_timestamp(frame_index, fps),
                label=str(detection.label),
                box=box,
                confidence=float(detection.confidence),
                track_id=assigned_track_id,
                model_name=result.model_name,
                model_version=model_version or result.model_name,
                annotation_source=annotation_source,
                visibility=_visibility_for_box(box, frame_width, frame_height),
            )
            annotations.append(record.to_dict())
            total_annotations += 1

        frame_dicts.append(
            {
                "frame_index": frame_index,
                "timestamp": _frame_timestamp(frame_index, fps),
                "annotations": annotations,
            }
        )

    return frame_dicts, total_annotations


def generate_annotations_from_video(
    video_path: str | Path,
    settings: Settings | None = None,
    *,
    detector: Detector | None = None,
    output_path: str | Path | None = None,
    fps_override: float | None = None,
    model_version: str = "",
    annotation_source: str = ANNOTATION_SOURCE_AI,
    max_frames: int | None = None,
    quality_control: bool = False,
) -> AnnotationGenerationResult:
    """Generate annotations for every frame of a video file.

    Writes a ground-truth-style JSON file (schema_version 1.0) and returns
    the result. The output is AI pseudo-labels, not human ground truth.

    When ``quality_control`` is true, automated quality-control findings are
    stored under ``quality_control`` in the output JSON. The original
    detections are never modified or deleted by this step.
    """
    active = settings or load_settings()
    detector_settings = getattr(detector, "settings", None) if detector is not None else None
    if detector is not None and detector_settings is not None and detector_settings != active:
        raise ValidationError("settings and detector must use the same configuration")

    active_detector = detector or Detector(active)
    import cv2 as _cv2

    source = Path(video_path)
    capture = _cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ProcessingError(f"Cannot open video: {source}")

    fps = fps_override
    if fps is None:
        fps = float(capture.get(_cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = float(active.tracking.frame_rate)
    width = int(capture.get(_cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(_cv2.CAP_PROP_FRAME_HEIGHT))

    frames_processed = 0
    frame_dicts: list[dict[str, Any]] = []
    total_annotations = 0
    warnings: list[str] = []

    while True:
        if max_frames is not None and frames_processed >= max_frames:
            break
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        valid = validate_frame(frame)
        frame_height, frame_width = valid.shape[:2]

        result: DetectionResult = active_detector.detect(valid)
        annotations: list[dict[str, Any]] = []
        for detection in result.detections:
            box = (
                float(detection.x1),
                float(detection.y1),
                float(detection.x2),
                float(detection.y2),
            )
            record = AnnotationRecord(
                frame_index=frames_processed,
                timestamp=_frame_timestamp(frames_processed, fps),
                label=str(detection.label),
                box=box,
                confidence=float(detection.confidence),
                track_id=None,
                model_name=result.model_name,
                model_version=model_version or result.model_name,
                annotation_source=annotation_source,
                visibility=_visibility_for_box(box, frame_width, frame_height),
            )
            annotations.append(record.to_dict())
            total_annotations += 1

        frame_dicts.append(
            {
                "frame_index": frames_processed,
                "timestamp": _frame_timestamp(frames_processed, fps),
                "annotations": annotations,
            }
        )
        frames_processed += 1

    capture.release()

    if frames_processed == 0:
        raise ProcessingError(f"No readable frames found in video: {source}")

    payload = {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "video": source.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_dicts,
        "metadata": {
            "annotation_source": annotation_source,
            "model_name": (
                active_detector.settings.model_path.name
                if getattr(active_detector, "settings", None) is not None
                else ""
            ),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "warning": "AI-generated pseudo-labels. Not human-verified ground truth.",
        },
    }
    if quality_control:
        from src.annotation.quality_control import check_annotations

        report = check_annotations(frame_dicts, width=frame_width, height=frame_height)
        payload["quality_control"] = report.to_dict()
        logger.info(
            "Quality control: %d finding(s), passed=%s",
            len(report.issues),
            report.passed,
        )

    if output_path is None:
        annotations_dir = (
            Path(active.outputs_dir) / "annotations"
            if hasattr(active, "outputs_dir")
            else Path("outputs/annotations")
        )
        output_path = safe_output_path(
            annotations_dir,
            f"{source.stem}_annotations.json",
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "Generated %d annotation(s) across %d frame(s) -> %s",
        total_annotations,
        frames_processed,
        output_path,
    )

    return AnnotationGenerationResult(
        output_path=output_path,
        frames_processed=frames_processed,
        total_annotations=total_annotations,
        model_name=payload["metadata"].get("model_name", ""),
        annotation_source=annotation_source,
        warnings=warnings,
    )
