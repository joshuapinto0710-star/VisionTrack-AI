"""Automated quality-control checks for AI-generated annotations.

These checks flag suspicious annotations. They never silently modify or delete
the original predictions. Each issue is reported with a reason so a reviewer
(or an automated refinement step) can decide what to do.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_EPSILON = 1e-9


@dataclass(frozen=True)
class QualityIssue:
    """One quality-control finding."""

    frame_index: int
    annotation_index: int
    issue_type: str
    message: str
    severity: str = "warning"  # "info", "warning", "error"


@dataclass
class QualityReport:
    """Aggregate quality-control result."""

    total_frames: int = 0
    total_annotations: int = 0
    issues: list[QualityIssue] = field(default_factory=list)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_frames": self.total_frames,
            "total_annotations": self.total_annotations,
            "issue_count": len(self.issues),
            "passed": self.passed,
            "issues": [
                {
                    "frame_index": issue.frame_index,
                    "annotation_index": issue.annotation_index,
                    "issue_type": issue.issue_type,
                    "message": issue.message,
                    "severity": issue.severity,
                }
                for issue in self.issues
            ],
        }


def check_annotations(
    frames: list[dict[str, Any]],
    *,
    width: int | None = None,
    height: int | None = None,
    duplicate_iou_threshold: float = 0.9,
    jump_threshold: float = 0.5,
    confidence_drop_threshold: float = 0.5,
) -> QualityReport:
    """Run automated quality-control checks on generated annotations.

    Checks performed:
    - Invalid bounding boxes (non-positive size, NaN/inf).
    - Boxes outside image boundaries.
    - Duplicate detections (high IoU, same class).
    - Missing detections (empty frame after a non-empty frame).
    - Sudden bounding-box jumps (center moves more than ``jump_threshold``
      of frame size between consecutive frames for the same object ID).
    - Class inconsistency (same object ID changes class).
    - Implausible dimensions (extreme aspect ratios).
    - Unusual confidence changes.
    """
    report = QualityReport(total_frames=len(frames))
    total_annotations = 0
    previous_centers: dict[int, tuple[float, float]] = {}
    previous_labels: dict[int, str] = {}
    previous_confidences: dict[int, float] = {}
    previous_frame_had_annotations = False
    seen_frame_indices: set[int] = set()
    previous_frame_index: int | None = None

    for frame in frames:
        raw_frame_index = frame.get("frame_index", 0)
        try:
            frame_index = int(raw_frame_index)
        except (TypeError, ValueError):
            report.issues.append(
                QualityIssue(
                    frame_index=-1,
                    annotation_index=-1,
                    issue_type="invalid_frame_index",
                    message=f"Frame index must be an integer, got {raw_frame_index!r}.",
                    severity="error",
                )
            )
            continue
        if frame_index < 0:
            report.issues.append(
                QualityIssue(
                    frame_index=frame_index,
                    annotation_index=-1,
                    issue_type="invalid_frame_index",
                    message=f"Frame index must be non-negative, got {frame_index}.",
                    severity="error",
                )
            )
        if frame_index in seen_frame_indices:
            report.issues.append(
                QualityIssue(
                    frame_index=frame_index,
                    annotation_index=-1,
                    issue_type="duplicate_frame",
                    message=f"Frame index {frame_index} appears more than once.",
                    severity="error",
                )
            )
        if previous_frame_index is not None and frame_index != previous_frame_index + 1:
            report.issues.append(
                QualityIssue(
                    frame_index=frame_index,
                    annotation_index=-1,
                    issue_type="frame_gap",
                    message=(
                        f"Frame index jumps from {previous_frame_index} to "
                        f"{frame_index}; expected {previous_frame_index + 1}."
                    ),
                    severity="info",
                )
            )
        seen_frame_indices.add(frame_index)
        previous_frame_index = frame_index

        annotations = frame.get("annotations", []) or []
        total_annotations += len(annotations)

        # Missing detection check.
        if not annotations and previous_frame_had_annotations:
            report.issues.append(
                QualityIssue(
                    frame_index=frame_index,
                    annotation_index=-1,
                    issue_type="missing_detection",
                    message="Frame has no detections after a frame with detections.",
                    severity="warning",
                )
            )

        # Duplicate detection check within frame.
        for i in range(len(annotations)):
            for j in range(i + 1, len(annotations)):
                a = annotations[i]
                b = annotations[j]
                box_a = a.get("box", [])
                box_b = b.get("box", [])
                same_label = a.get("label") == b.get("label")
                iou_value = _iou(box_a, box_b)
                high_iou = iou_value >= duplicate_iou_threshold
                if high_iou and same_label:
                    report.issues.append(
                        QualityIssue(
                            frame_index=frame_index,
                            annotation_index=j,
                            issue_type="duplicate_detection",
                            message=(
                                f"Annotations {i} and {j} are near-duplicates "
                                f"(IoU >= {duplicate_iou_threshold})."
                            ),
                            severity="warning",
                        )
                    )

        for ann_index, annotation in enumerate(annotations):
            box = annotation.get("box", [])
            label = str(annotation.get("label", "unknown"))
            confidence = float(annotation.get("confidence", 0.0))
            track_id = annotation.get("track_id")
            if track_id is None:
                track_id = annotation.get("object_id")
            try:
                track_id_int = (
                    int(track_id) if track_id is not None and int(track_id) >= 0 else None
                )
            except (TypeError, ValueError):
                track_id_int = None

            # Invalid box checks.
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="invalid_box",
                        message=f"Box must have 4 values, got {box!r}.",
                        severity="error",
                    )
                )
                continue
            try:
                x1, y1, x2, y2 = (float(v) for v in box)
            except (TypeError, ValueError):
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="invalid_box",
                        message=f"Box values must be numbers, got {box!r}.",
                        severity="error",
                    )
                )
                continue
            if not all(_is_finite(v) for v in (x1, y1, x2, y2)):
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="invalid_box",
                        message="Box contains non-finite values.",
                        severity="error",
                    )
                )
                continue
            if x2 <= x1 or y2 <= y1:
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="invalid_box",
                        message="Box has non-positive width or height.",
                        severity="error",
                    )
                )
                continue

            # Boundary check.
            out_of_bounds = x1 < 0 or y1 < 0 or x2 > width or y2 > height
            if width is not None and height is not None and out_of_bounds:
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="box_outside_boundary",
                        message=(
                            f"Box ({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}) "
                            f"exceeds frame {width}x{height}."
                        ),
                        severity="warning",
                    )
                )

            # Aspect ratio check.
            aspect = (x2 - x1) / max(y2 - y1, _EPSILON)
            if aspect > 10 or aspect < 0.1:
                report.issues.append(
                    QualityIssue(
                        frame_index=frame_index,
                        annotation_index=ann_index,
                        issue_type="implausible_dimensions",
                        message=f"Extreme aspect ratio {aspect:.2f}.",
                        severity="info",
                    )
                )

            # Track-based checks.
            if track_id_int is not None and track_id_int >= 0:
                center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                frame_size = max((width or 1) + (height or 1), 1)
                if track_id_int in previous_centers:
                    prev = previous_centers[track_id_int]
                    dx = center[0] - prev[0]
                    dy = center[1] - prev[1]
                    distance = (dx * dx + dy * dy) ** 0.5
                    if distance / frame_size > jump_threshold:
                        report.issues.append(
                            QualityIssue(
                                frame_index=frame_index,
                                annotation_index=ann_index,
                                issue_type="sudden_jump",
                                message=(
                                    f"Track {track_id_int} moved {distance:.1f}px between frames."
                                ),
                                severity="warning",
                            )
                        )
                if track_id_int in previous_labels and previous_labels[track_id_int] != label:
                    report.issues.append(
                        QualityIssue(
                            frame_index=frame_index,
                            annotation_index=ann_index,
                            issue_type="class_inconsistency",
                            message=(
                                f"Track {track_id_int} changed class from "
                                f"{previous_labels[track_id_int]!r} to {label!r}."
                            ),
                            severity="warning",
                        )
                    )
                if track_id_int in previous_confidences:
                    prev_conf = previous_confidences[track_id_int]
                    relative_change = abs(confidence - prev_conf) / prev_conf
                    if prev_conf > 0 and relative_change > confidence_drop_threshold:
                        report.issues.append(
                            QualityIssue(
                                frame_index=frame_index,
                                annotation_index=ann_index,
                                issue_type="confidence_change",
                                message=(
                                    f"Track {track_id_int} confidence changed "
                                    f"from {prev_conf:.2f} to {confidence:.2f}."
                                ),
                                severity="info",
                            )
                        )

                previous_centers[track_id_int] = center
                previous_labels[track_id_int] = label
                previous_confidences[track_id_int] = confidence

        previous_frame_had_annotations = len(annotations) > 0

    report.total_annotations = total_annotations
    report.passed = not any(issue.severity == "error" for issue in report.issues)
    return report


def _iou(box_a: Any, box_b: Any) -> float:
    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
        bx1, by1, bx2, by2 = (float(v) for v in box_b)
    except (TypeError, ValueError):
        return 0.0
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= _EPSILON:
        return 0.0
    return intersection / union


def _is_finite(value: float) -> bool:
    import math

    return math.isfinite(value)
