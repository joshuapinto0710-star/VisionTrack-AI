"""Manual ground-truth annotation loading and conversion helpers.

The helpers in this module do not run detection or tracking. They load a
small, manually created JSON annotation file and convert it to the shapes
expected by :func:`src.evaluation.metrics.evaluate_detections` and
:func:`src.evaluation.metrics.evaluate_tracking`.

The format is intentionally simple. It stores frame indices, object identities,
class labels, bounding boxes, and optional crossing directions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.exceptions import FileHandlingError, ValidationError

GROUND_TRUTH_SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({GROUND_TRUTH_SCHEMA_VERSION})
VALID_CROSSING_DIRECTIONS = frozenset({"in", "out"})

_FRAME_INDEX_ALIASES = ("frame_index", "frame", "frame_id", "frame_number")
_OBJECT_ID_ALIASES = ("object_id", "id", "object", "track_id", "identity")
_LABEL_ALIASES = ("label", "class", "class_name", "category", "name")
_BOX_ALIASES = ("box", "bbox", "bounding_box", "box_xyxy", "xyxy")
_CROSSING_ALIASES = ("crossing", "direction", "crossing_direction")


@dataclass(frozen=True)
class GroundTruthAnnotation:
    """One manually annotated object in one frame."""

    object_id: int
    label: str
    box: tuple[float, float, float, float]
    crossing: str | None = None

    @property
    def x1(self) -> float:
        return self.box[0]

    @property
    def y1(self) -> float:
        return self.box[1]

    @property
    def x2(self) -> float:
        return self.box[2]

    @property
    def y2(self) -> float:
        return self.box[3]


@dataclass(frozen=True)
class GroundTruthFrame:
    """Manual annotations for one video frame."""

    frame_index: int
    annotations: tuple[GroundTruthAnnotation, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GroundTruthDataset:
    """A versioned set of manual ground-truth annotations."""

    schema_version: str
    frames: tuple[GroundTruthFrame, ...]
    video: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# Backward/alternative names.
GroundTruth = GroundTruthDataset
GroundTruthData = GroundTruthDataset
AnnotatedFrame = GroundTruthFrame
GroundTruthObject = GroundTruthAnnotation
Annotation = GroundTruthAnnotation
FrameAnnotations = GroundTruthFrame


def _first_present(mapping: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for alias in aliases:
        if alias in mapping and mapping[alias] is not None:
            return mapping[alias]
    return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_box(
    box: Any, *, width: int | None, height: int | None
) -> tuple[float, float, float, float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValidationError(f"Bounding box must contain exactly four numbers, got {box!r}")
    if not all(_is_number(value) for value in box):
        raise ValidationError(f"Bounding box values must be finite numbers, got {box!r}")
    x1, y1, x2, y2 = (float(value) for value in box)
    if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
        raise ValidationError(f"Bounding box coordinates must be non-negative, got {box!r}")
    if x2 <= x1 or y2 <= y1:
        raise ValidationError(f"Bounding box must have positive width and height, got {box!r}")
    if width is not None and x2 > width:
        raise ValidationError(f"Bounding box x2 exceeds video width {width}: {box!r}")
    if height is not None and y2 > height:
        raise ValidationError(f"Bounding box y2 exceeds video height {height}: {box!r}")
    return (x1, y1, x2, y2)


def _validate_annotation(
    raw: Any,
    *,
    width: int | None,
    height: int | None,
    seen_ids: set[int],
) -> GroundTruthAnnotation:
    if not isinstance(raw, dict):
        raise ValidationError(f"Annotation must be a JSON object, got {type(raw).__name__}")

    object_id = _first_present(raw, _OBJECT_ID_ALIASES)
    if not _is_int(object_id):
        raise ValidationError(f"Annotation is missing a valid integer object ID: {raw!r}")
    if object_id in seen_ids:
        raise ValidationError(f"Duplicate object ID {object_id} in the same frame")

    label = _first_present(raw, _LABEL_ALIASES)
    if not isinstance(label, str) or not label.strip():
        raise ValidationError(f"Annotation is missing a non-empty class label: {raw!r}")
    label = label.strip()

    box_value = _first_present(raw, _BOX_ALIASES)
    box = _validate_box(box_value, width=width, height=height)

    crossing_value = _first_present(raw, _CROSSING_ALIASES)
    crossing: str | None = None
    if crossing_value is not None:
        if not isinstance(crossing_value, str):
            raise ValidationError(
                f"Crossing direction must be a string or null, got {crossing_value!r}"
            )
        crossing = crossing_value.strip().lower()
        if crossing not in VALID_CROSSING_DIRECTIONS:
            raise ValidationError(
                f"Crossing direction must be 'in' or 'out', got {crossing_value!r}"
            )

    seen_ids.add(object_id)
    return GroundTruthAnnotation(
        object_id=int(object_id),
        label=label,
        box=box,
        crossing=crossing,
    )


def _validate_frame(
    raw: Any,
    *,
    width: int | None,
    height: int | None,
    seen_frame_indices: set[int],
) -> GroundTruthFrame:
    if not isinstance(raw, dict):
        raise ValidationError(f"Frame entry must be a JSON object, got {type(raw).__name__}")

    frame_index = _first_present(raw, _FRAME_INDEX_ALIASES)
    if not _is_int(frame_index) or int(frame_index) < 0:
        raise ValidationError(
            f"Frame entry is missing a valid non-negative integer frame index: {raw!r}"
        )
    frame_index = int(frame_index)
    if frame_index in seen_frame_indices:
        raise ValidationError(f"Duplicate frame index: {frame_index}")

    annotations_raw = raw.get("annotations")
    if annotations_raw is None:
        annotations_raw = raw.get("objects")
    if annotations_raw is None:
        annotations_raw = raw.get("detections")
    if not isinstance(annotations_raw, list):
        raise ValidationError(f"Frame {frame_index} is missing an annotations list")

    seen_ids: set[int] = set()
    annotations: list[GroundTruthAnnotation] = []
    for annotation_raw in annotations_raw:
        annotations.append(
            _validate_annotation(
                annotation_raw,
                width=width,
                height=height,
                seen_ids=seen_ids,
            )
        )

    seen_frame_indices.add(frame_index)
    return GroundTruthFrame(frame_index=frame_index, annotations=tuple(annotations))


def load_ground_truth(path: str | Path) -> GroundTruthDataset:
    """Load and validate a versioned ground-truth JSON file.

    Raises ``ValidationError`` for malformed JSON or schema violations and
    ``FileHandlingError`` when the file cannot be read.
    """
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValidationError("Ground-truth path must not be empty")

    resolved = Path(path).expanduser()
    try:
        text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValidationError(f"Ground-truth file not found: {resolved}") from exc
    except OSError as exc:
        raise FileHandlingError(f"Cannot read ground-truth file: {resolved}") from exc

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed ground-truth JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValidationError("Ground-truth JSON must contain a top-level object")

    schema_version = payload.get("schema_version")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise ValidationError("Ground-truth JSON is missing schema_version")
    schema_version = schema_version.strip()
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValidationError(
            f"Unsupported ground-truth schema version {schema_version!r}; "
            f"supported versions: {', '.join(sorted(SUPPORTED_SCHEMA_VERSIONS))}"
        )

    frames_raw = payload.get("frames")
    if not isinstance(frames_raw, list):
        raise ValidationError("Ground-truth JSON is missing a frames list")

    video = payload.get("video")
    if video is not None and not isinstance(video, str):
        raise ValidationError("video must be a string when provided")

    width = payload.get("width")
    if width is not None and (not _is_int(width) or int(width) < 1):
        raise ValidationError(f"width must be a positive integer, got {width!r}")
    height = payload.get("height")
    if height is not None and (not _is_int(height) or int(height) < 1):
        raise ValidationError(f"height must be a positive integer, got {height!r}")
    fps = payload.get("fps")
    if fps is not None and (not _is_number(fps) or float(fps) <= 0):
        raise ValidationError(f"fps must be a positive number, got {fps!r}")

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValidationError("metadata must be a JSON object when provided")

    known_keys = {
        "schema_version",
        "video",
        "width",
        "height",
        "fps",
        "frames",
        "metadata",
    }
    extra_metadata = {key: value for key, value in payload.items() if key not in known_keys}
    metadata = {**extra_metadata, **metadata}

    width_int = int(width) if width is not None else None
    height_int = int(height) if height is not None else None

    seen_frame_indices: set[int] = set()
    frames: list[GroundTruthFrame] = []
    for frame_raw in frames_raw:
        frames.append(
            _validate_frame(
                frame_raw,
                width=width_int,
                height=height_int,
                seen_frame_indices=seen_frame_indices,
            )
        )

    return GroundTruthDataset(
        schema_version=schema_version,
        frames=tuple(frames),
        video=video,
        width=width_int,
        height=height_int,
        fps=float(fps) if fps is not None else None,
        metadata=metadata,
    )


# Aliases for likely import names.
load_ground_truth_dataset = load_ground_truth
read_ground_truth = load_ground_truth
parse_ground_truth = load_ground_truth
load_annotations = load_ground_truth


def ground_truth_frame_indices(dataset: GroundTruthDataset) -> list[int]:
    """Return the frame indices contained in a ground-truth dataset."""
    return [frame.frame_index for frame in dataset.frames]


def detection_ground_truth_for_frame(
    dataset: GroundTruthDataset,
    frame_index: int,
) -> list[dict[str, Any]]:
    """Return detection-style ground truth for one frame.

    The returned dictionaries use the same box and label keys accepted by
    :func:`src.evaluation.metrics.evaluate_detections`.
    """
    for frame in dataset.frames:
        if frame.frame_index == frame_index:
            return [
                {
                    "x1": annotation.x1,
                    "y1": annotation.y1,
                    "x2": annotation.x2,
                    "y2": annotation.y2,
                    "label": annotation.label,
                }
                for annotation in frame.annotations
            ]
    return []


def detection_ground_truth_frames(
    dataset: GroundTruthDataset,
) -> list[list[dict[str, Any]]]:
    """Return detection-style ground truth for every annotated frame."""
    return [
        [
            {
                "x1": annotation.x1,
                "y1": annotation.y1,
                "x2": annotation.x2,
                "y2": annotation.y2,
                "label": annotation.label,
            }
            for annotation in frame.annotations
        ]
        for frame in dataset.frames
    ]


def tracking_ground_truth_frames(
    dataset: GroundTruthDataset,
) -> list[list[tuple[int, float, float, float, float]]]:
    """Return tracking-style ground truth for every annotated frame.

    Each item is ``(object_id, x1, y1, x2, y2)``, which is accepted by
    :func:`src.evaluation.metrics.evaluate_tracking`.
    """
    return [
        [
            (annotation.object_id, annotation.x1, annotation.y1, annotation.x2, annotation.y2)
            for annotation in frame.annotations
        ]
        for frame in dataset.frames
    ]


def counting_ground_truth(dataset: GroundTruthDataset) -> dict[str, Any]:
    """Summarise manual ground truth for counting comparison.

    This helper does not calculate an accuracy score. Counting has no standard
    metric helper in this project yet, so callers compare these values with
    pipeline outputs manually.
    """
    object_ids = {
        annotation.object_id for frame in dataset.frames for annotation in frame.annotations
    }
    labels_by_id: dict[int, str] = {}
    for frame in dataset.frames:
        for annotation in frame.annotations:
            labels_by_id[annotation.object_id] = annotation.label

    unique_counts: dict[str, int] = {}
    for object_id in object_ids:
        label = labels_by_id.get(object_id, "unknown")
        unique_counts[label] = unique_counts.get(label, 0) + 1

    crossings: list[dict[str, Any]] = []
    crossing_counts = {"in": 0, "out": 0}
    for frame in dataset.frames:
        for annotation in frame.annotations:
            if annotation.crossing is not None:
                crossing = {
                    "frame_index": frame.frame_index,
                    "object_id": annotation.object_id,
                    "label": annotation.label,
                    "direction": annotation.crossing,
                }
                crossings.append(crossing)
                crossing_counts[annotation.crossing] += 1

    return {
        "unique_object_ids": sorted(object_ids),
        "total_unique_objects": len(object_ids),
        "unique_counts": unique_counts,
        "crossing_events": crossings,
        "crossing_counts": crossing_counts,
        "total_crossings": len(crossings),
    }


def evaluate_detections_with_ground_truth(
    predictions: Any,
    ground_truth: GroundTruthDataset,
    *,
    frame_index: int | None = None,
    iou_threshold: float = 0.5,
    classes: Any = None,
) -> Any:
    """Evaluate detections against a loaded ground-truth dataset.

    When ``frame_index`` is provided, only that frame is evaluated. Otherwise
    all annotated frames are evaluated as one flattened detection set, which is
    useful only for simple smoke checks.
    """
    from src.evaluation.metrics import evaluate_detections

    if frame_index is None:
        gt_items = [
            item
            for frame_items in detection_ground_truth_frames(ground_truth)
            for item in frame_items
        ]
    else:
        gt_items = detection_ground_truth_for_frame(ground_truth, frame_index)
    return evaluate_detections(predictions, gt_items, iou_threshold=iou_threshold, classes=classes)


def evaluate_tracking_with_ground_truth(
    predictions: Any,
    ground_truth: GroundTruthDataset,
    *,
    iou_threshold: float = 0.5,
) -> Any:
    """Evaluate tracking predictions against a loaded ground-truth dataset."""
    from src.evaluation.metrics import evaluate_tracking

    return evaluate_tracking(
        tracking_ground_truth_frames(ground_truth),
        predictions,
        iou_threshold=iou_threshold,
    )
