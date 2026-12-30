"""Evaluation metrics for VisionTrack AI.

The functions in this module are pure calculations. They do not run detection,
tracking, or model inference.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.exceptions import ValidationError

_EPSILON = 1e-12


def _as_box(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, Mapping):
        if "box" in value:
            return _as_box(value["box"])
        if all(key in value for key in ("x1", "y1", "x2", "y2")):
            return (
                float(value["x1"]),
                float(value["y1"]),
                float(value["x2"]),
                float(value["y2"]),
            )
        if all(key in value for key in ("left", "top", "right", "bottom")):
            return (
                float(value["left"]),
                float(value["top"]),
                float(value["right"]),
                float(value["bottom"]),
            )
    if isinstance(value, (tuple, list)):
        if len(value) == 4 and all(isinstance(v, (int, float)) for v in value):
            return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
        if len(value) >= 4 and all(isinstance(v, (int, float)) for v in value[:4]):
            return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))
    if (
        hasattr(value, "x1")
        and hasattr(value, "y1")
        and hasattr(value, "x2")
        and hasattr(value, "y2")
    ):
        return (float(value.x1), float(value.y1), float(value.x2), float(value.y2))
    if hasattr(value, "box"):
        return _as_box(value.box)
    raise ValidationError(f"Cannot convert value to a bounding box: {value!r}")


def _as_label(value: Any) -> str:
    if isinstance(value, (tuple, list)) and len(value) >= 5:
        return str(value[4])
    if isinstance(value, Mapping):
        if "label" in value:
            return str(value["label"])
        if "class_name" in value:
            return str(value["class_name"])
        if "name" in value:
            return str(value["name"])
        if "class" in value:
            return str(value["class"])
        if "class_id" in value:
            return str(value["class_id"])
        if "category" in value:
            return str(value["category"])
    if hasattr(value, "label"):
        return str(value.label)
    if hasattr(value, "class_name"):
        return str(value.class_name)
    if hasattr(value, "name"):
        return str(value.name)
    if hasattr(value, "class_id"):
        return str(value.class_id)
    return "unknown"


def _as_score(value: Any) -> float:
    if isinstance(value, Mapping):
        for key in ("confidence", "score", "conf"):
            if key in value:
                try:
                    return float(value[key])
                except (TypeError, ValueError):
                    break
    if hasattr(value, "confidence"):
        try:
            return float(value.confidence)
        except (TypeError, ValueError):
            pass
    if hasattr(value, "score"):
        try:
            return float(value.score)
        except (TypeError, ValueError):
            pass
    if isinstance(value, (tuple, list)) and len(value) >= 6:
        try:
            return float(value[5])
        except (TypeError, ValueError):
            pass
    return 1.0


def _as_track_id(value: Any) -> int | None:
    if isinstance(value, Mapping):
        for key in ("track_id", "id", "identity", "track"):
            if key in value:
                try:
                    return int(value[key])
                except (TypeError, ValueError):
                    return None
    if hasattr(value, "track_id"):
        try:
            return int(value.track_id)
        except (TypeError, ValueError):
            return None
    if hasattr(value, "id"):
        try:
            return int(value.id)
        except (TypeError, ValueError):
            return None
    if isinstance(value, (tuple, list)) and len(value) >= 5:
        # Common forms: (track_id, x1, y1, x2, y2) or (x1, y1, x2, y2, track_id)
        first = value[0]
        last = value[-1]
        if isinstance(first, (int,)) and not isinstance(first, bool):
            return int(first)
        if isinstance(last, (int,)) and not isinstance(last, bool):
            return int(last)
    return None


def _normalize_detection_item(
    item: Any, is_prediction: bool
) -> tuple[tuple[float, float, float, float], str, float]:
    box = _as_box(item)
    label = _as_label(item)
    score = _as_score(item) if is_prediction else 1.0
    return box, label, score


def _normalize_tracking_item(item: Any) -> tuple[int | None, tuple[float, float, float, float]]:
    if (
        isinstance(item, (tuple, list))
        and len(item) >= 5
        and isinstance(item[0], int)
        and not isinstance(item[0], bool)
    ):
        track_id = int(item[0])
        box = _as_box(item[1:5])
    else:
        track_id = _as_track_id(item)
        box = _as_box(item)
        if (
            track_id is None
            and isinstance(item, (tuple, list))
            and len(item) >= 5
            and (not isinstance(item[0], (int,)) or isinstance(item[0], bool))
        ):
            try:
                track_id = int(item[-1])
                box = _as_box(item[:4])
            except (TypeError, ValueError):
                track_id = None
    return track_id, box


def iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute intersection over union for two boxes in ``(x1, y1, x2, y2)`` form."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= _EPSILON:
        return 0.0
    return intersection / union


def precision_recall_f1(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 score from detection counts."""
    tp = max(0, int(true_positives))
    fp = max(0, int(false_positives))
    fn = max(0, int(false_negatives))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _match_for_class(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_threshold: float,
) -> tuple[int, int, int, list[float]]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValidationError(f"iou_threshold must be between 0.0 and 1.0, got {iou_threshold}")
    pred_items = [_normalize_detection_item(item, True) for item in predictions]
    gt_items = [_normalize_detection_item(item, False) for item in ground_truth]
    pred_items.sort(key=lambda item: item[2], reverse=True)

    matched_gt: set[int] = set()
    true_positives = 0
    matched_ious: list[float] = []
    for pred_box, _label, _score in pred_items:
        best_index = -1
        best_iou = iou_threshold
        for index, (gt_box, _gt_label, _gt_score) in enumerate(gt_items):
            if index in matched_gt:
                continue
            value = iou(pred_box, gt_box)
            if value >= best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0:
            matched_gt.add(best_index)
            true_positives += 1
            matched_ious.append(best_iou)

    false_positives = len(pred_items) - true_positives
    false_negatives = len(gt_items) - true_positives
    return true_positives, false_positives, false_negatives, matched_ious


@dataclass
class DetectionEvaluationResult:
    iou_threshold: float
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    total_predictions: int = 0
    total_ground_truth: int = 0
    matched_ious: list[float] = field(default_factory=list)
    per_class: dict[str, dict[str, Any]] = field(default_factory=dict)
    average_precision: float | None = None
    average_precision_by_class: dict[str, float] = field(default_factory=dict)
    mean_average_precision: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "total_predictions": self.total_predictions,
            "total_ground_truth": self.total_ground_truth,
            "matched_ious": list(self.matched_ious),
            "per_class": self.per_class,
            "average_precision": self.average_precision,
            "average_precision_by_class": self.average_precision_by_class,
            "mean_average_precision": self.mean_average_precision,
            "warnings": list(self.warnings),
        }


def _filter_by_class(items: Sequence[Any], class_name: str | None) -> list[Any]:
    if class_name is None:
        return list(items)
    result = []
    for item in items:
        if _as_label(item) == str(class_name):
            result.append(item)
    return result


def average_precision(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_threshold: float = 0.5,
    class_name: str | None = None,
) -> float:
    """Compute average precision for one class using all-point interpolation."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValidationError(f"iou_threshold must be between 0.0 and 1.0, got {iou_threshold}")
    pred_items = [
        _normalize_detection_item(item, True) for item in _filter_by_class(predictions, class_name)
    ]
    gt_items = [
        _normalize_detection_item(item, False)
        for item in _filter_by_class(ground_truth, class_name)
    ]
    if not gt_items:
        return 0.0
    if not pred_items:
        return 0.0

    pred_items.sort(key=lambda item: item[2], reverse=True)
    matched_gt: set[int] = set()
    tp_flags: list[int] = []
    for pred_box, _label, _score in pred_items:
        best_index = -1
        best_iou = iou_threshold
        for index, (gt_box, _gt_label, _gt_score) in enumerate(gt_items):
            if index in matched_gt:
                continue
            value = iou(pred_box, gt_box)
            if value >= best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0:
            matched_gt.add(best_index)
            tp_flags.append(1)
        else:
            tp_flags.append(0)

    tp_cumulative = 0
    fp_cumulative = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for flag in tp_flags:
        if flag == 1:
            tp_cumulative += 1
        else:
            fp_cumulative += 1
        recalls.append(tp_cumulative / len(gt_items))
        precisions.append(tp_cumulative / (tp_cumulative + fp_cumulative))

    # All-point interpolation.
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    ap = 0.0
    for index in range(1, len(mrec)):
        if mrec[index] != mrec[index - 1]:
            ap += (mrec[index] - mrec[index - 1]) * mpre[index]
    return float(ap)


def mean_average_precision(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_threshold: float = 0.5,
    classes: Iterable[str] | None = None,
) -> float:
    """Compute mean average precision across classes."""
    if classes is None:
        class_set = {_as_label(item) for item in ground_truth}
        if not class_set:
            class_set = {_as_label(item) for item in predictions}
    else:
        class_set = {str(item) for item in classes}
    if not class_set:
        return 0.0
    values = [
        average_precision(predictions, ground_truth, iou_threshold, class_name)
        for class_name in class_set
    ]
    return float(sum(values) / len(values)) if values else 0.0


COCO_IOU_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)

SMALL_OBJECT_AREA_LIMIT = 32 * 32
MEDIUM_OBJECT_AREA_LIMIT = 96 * 96


def object_size_category(box: Any) -> str:
    """Return the COCO-style size category for a box or object."""
    x1, y1, x2, y2 = _as_box(box)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area < SMALL_OBJECT_AREA_LIMIT:
        return "small"
    if area <= MEDIUM_OBJECT_AREA_LIMIT:
        return "medium"
    return "large"


def average_precision_at_thresholds(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_thresholds: Iterable[float] | None = None,
    class_name: str | None = None,
) -> float:
    """Average AP across the supplied IoU thresholds."""
    thresholds = tuple(iou_thresholds or COCO_IOU_THRESHOLDS)
    if not thresholds:
        raise ValidationError("iou_thresholds must not be empty")
    values = [
        average_precision(predictions, ground_truth, float(threshold), class_name)
        for threshold in thresholds
    ]
    return float(sum(values) / len(values))


def mean_average_precision_at_thresholds(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_thresholds: Iterable[float] | None = None,
    classes: Iterable[str] | None = None,
) -> float:
    """Compute COCO-style mAP averaged over classes and IoU thresholds."""
    if classes is None:
        class_set = {_as_label(item) for item in ground_truth}
        if not class_set:
            class_set = {_as_label(item) for item in predictions}
    else:
        class_set = {str(item) for item in classes}
    if not class_set:
        return 0.0
    thresholds = tuple(iou_thresholds or COCO_IOU_THRESHOLDS)
    values = [
        average_precision_at_thresholds(predictions, ground_truth, thresholds, class_name)
        for class_name in class_set
    ]
    return float(sum(values) / len(values)) if values else 0.0


def coco_map(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    classes: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return COCO-style AP at 0.50, 0.75 and 0.50:0.95."""
    if classes is None:
        class_set = {_as_label(item) for item in ground_truth}
        if not class_set:
            class_set = {_as_label(item) for item in predictions}
    else:
        class_set = {str(item) for item in classes}
    per_class = {}
    for class_name in sorted(class_set):
        per_class[class_name] = {
            "ap_50": average_precision(predictions, ground_truth, 0.50, class_name),
            "ap_75": average_precision(predictions, ground_truth, 0.75, class_name),
            "ap_50_95": average_precision_at_thresholds(
                predictions, ground_truth, COCO_IOU_THRESHOLDS, class_name
            ),
        }
    return {
        "ap_50": mean_average_precision(predictions, ground_truth, 0.50, classes),
        "ap_75": mean_average_precision(predictions, ground_truth, 0.75, classes),
        "map_50_95": mean_average_precision_at_thresholds(
            predictions, ground_truth, COCO_IOU_THRESHOLDS, classes
        ),
        "per_class": per_class,
        "iou_thresholds": list(COCO_IOU_THRESHOLDS),
    }


def size_stratified_counts(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_threshold: float = 0.5,
    class_name: str | None = None,
) -> dict[str, dict[str, int | float]]:
    """Count TP, FP and FN by ground-truth/prediction object size."""
    pred_items = [
        _normalize_detection_item(item, True) for item in _filter_by_class(predictions, class_name)
    ]
    gt_items = [
        _normalize_detection_item(item, False)
        for item in _filter_by_class(ground_truth, class_name)
    ]
    pred_items.sort(key=lambda item: item[2], reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for pi, (pred_box, _label, _score) in enumerate(pred_items):
        best_index = -1
        best_iou = iou_threshold
        for gi, (gt_box, _gt_label, _gt_score) in enumerate(gt_items):
            if gi in matched_gt:
                continue
            value = iou(pred_box, gt_box)
            if value >= best_iou:
                best_iou = value
                best_index = gi
        if best_index >= 0:
            matched_gt.add(best_index)
            matched_pred.add(pi)

    buckets = ("small", "medium", "large")
    counts = {
        bucket: {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
        for bucket in buckets
    }
    for gi, (gt_box, _label, _score) in enumerate(gt_items):
        size = object_size_category(gt_box)
        if gi in matched_gt:
            counts[size]["true_positives"] += 1
        else:
            counts[size]["false_negatives"] += 1
    for pi, (pred_box, _label, _score) in enumerate(pred_items):
        if pi in matched_pred:
            continue
        size = object_size_category(pred_box)
        counts[size]["false_positives"] += 1

    for bucket in buckets:
        tp = counts[bucket]["true_positives"]
        fp = counts[bucket]["false_positives"]
        fn = counts[bucket]["false_negatives"]
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        counts[bucket].update(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "total_ground_truth": tp + fn,
                "total_predictions": tp + fp,
            }
        )
    return counts


def evaluate_detections(
    predictions: Sequence[Any],
    ground_truth: Sequence[Any],
    iou_threshold: float = 0.5,
    classes: Iterable[str] | None = None,
) -> DetectionEvaluationResult:
    """Evaluate detection predictions against ground truth."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValidationError(f"iou_threshold must be between 0.0 and 1.0, got {iou_threshold}")

    pred_list = list(predictions or [])
    gt_list = list(ground_truth or [])
    result = DetectionEvaluationResult(iou_threshold=iou_threshold)
    result.total_predictions = len(pred_list)
    result.total_ground_truth = len(gt_list)
    warnings: list[str] = []
    if not gt_list:
        warnings.append(
            "No ground-truth annotations were provided; detection metrics are not meaningful."
        )
    if not pred_list:
        warnings.append("No predictions were provided.")

    classes_to_eval: list[str]
    if classes is None:
        classes_to_eval = sorted(
            {_as_label(item) for item in gt_list} | {_as_label(item) for item in pred_list}
        )
    else:
        classes_to_eval = [str(item) for item in classes]

    all_tp = all_fp = all_fn = 0
    all_ious: list[float] = []
    ap_values: list[float] = []
    ap_by_class: dict[str, float] = {}

    for class_name in classes_to_eval:
        class_preds = _filter_by_class(pred_list, class_name)
        class_gts = _filter_by_class(gt_list, class_name)
        tp, fp, fn, matched_ious = _match_for_class(class_preds, class_gts, iou_threshold)
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        class_ap = (
            average_precision(pred_list, gt_list, iou_threshold, class_name) if class_gts else 0.0
        )
        result.per_class[class_name] = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_predictions": len(class_preds),
            "total_ground_truth": len(class_gts),
            "average_precision": class_ap,
        }
        all_tp += tp
        all_fp += fp
        all_fn += fn
        all_ious.extend(matched_ious)
        ap_by_class[class_name] = class_ap
        if class_gts:
            ap_values.append(class_ap)

    result.true_positives = all_tp
    result.false_positives = all_fp
    result.false_negatives = all_fn
    result.matched_ious = all_ious
    result.precision, result.recall, result.f1 = precision_recall_f1(all_tp, all_fp, all_fn)
    result.average_precision_by_class = ap_by_class
    result.average_precision = (sum(ap_values) / len(ap_values)) if ap_values else 0.0
    result.mean_average_precision = result.average_precision
    result.warnings = warnings
    return result


# --------------------------------------------------------------------------- #
# Tracking metrics
# --------------------------------------------------------------------------- #


@dataclass
class TrackingEvaluationResult:
    """Result of one CLEAR-MOT-style tracking evaluation.

    Definitions used here:
    - Per-frame matching is greedy by IoU on pairs with IoU >= ``iou_threshold``.
    - MOTA = 1 - (FN + FP + ID switches) / ground-truth boxes. It can be negative.
    - MOTP is the mean IoU of matched pairs (higher is better). This is the
      IoU-based convention, not the average distance convention.
    - An ID switch counts each time a matched ground-truth identity is matched
      to a prediction ID that differs from its previous matched prediction ID.
    - A fragment is an interior gap in a ground-truth identity's matched frames.
    - IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN). IDTP is the number of matched
      frame pairs that agree with the one-to-one identity assignment.
      IDFN = total ground-truth boxes - IDTP and IDFP = total prediction boxes -
      IDTP, so missed and extra boxes are penalised.
    """

    iou_threshold: float
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    id_switches: int = 0
    fragments: int = 0
    mota: float = 0.0
    motp: float = 0.0
    idf1: float = 0.0
    id_true_positives: int = 0
    id_false_positives: int = 0
    id_false_negatives: int = 0
    id_precision: float = 0.0
    id_recall: float = 0.0
    mostly_tracked: int = 0
    mostly_lost: int = 0
    partially_tracked: int = 0
    total_ground_truth: int = 0
    total_predictions: int = 0
    frames: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def mean_matched_iou(self) -> float:
        """Alias for ``motp`` (mean IoU of matched pairs)."""
        return self.motp

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou_threshold": self.iou_threshold,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "id_switches": self.id_switches,
            "fragments": self.fragments,
            "mota": self.mota,
            "motp": self.motp,
            "mean_matched_iou": self.motp,
            "idf1": self.idf1,
            "id_true_positives": self.id_true_positives,
            "id_false_positives": self.id_false_positives,
            "id_false_negatives": self.id_false_negatives,
            "id_precision": self.id_precision,
            "id_recall": self.id_recall,
            "mostly_tracked": self.mostly_tracked,
            "mostly_lost": self.mostly_lost,
            "partially_tracked": self.partially_tracked,
            "total_ground_truth": self.total_ground_truth,
            "total_predictions": self.total_predictions,
            "frames": self.frames,
            "warnings": list(self.warnings),
        }


def _normalize_frame_items(frame: Any) -> list[Any]:
    if frame is None:
        return []
    if isinstance(frame, Mapping):
        for key in ("detections", "tracks", "boxes", "objects", "items"):
            if key in frame:
                return list(frame[key] or [])
        return list(frame.values()) if frame else []
    if isinstance(frame, (list, tuple, set)):
        return list(frame)
    return [frame]


def evaluate_tracking(
    ground_truth: Sequence[Any],
    predictions: Sequence[Any],
    iou_threshold: float = 0.5,
) -> TrackingEvaluationResult:
    """Evaluate tracking predictions against ground-truth track identities."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValidationError(f"iou_threshold must be between 0.0 and 1.0, got {iou_threshold}")

    gt_frames = [_normalize_frame_items(frame) for frame in (ground_truth or [])]
    pred_frames = [_normalize_frame_items(frame) for frame in (predictions or [])]
    frame_count = max(len(gt_frames), len(pred_frames))
    if len(gt_frames) < frame_count:
        gt_frames.extend([[] for _ in range(frame_count - len(gt_frames))])
    if len(pred_frames) < frame_count:
        pred_frames.extend([[] for _ in range(frame_count - len(pred_frames))])

    result = TrackingEvaluationResult(iou_threshold=iou_threshold, frames=frame_count)
    warnings: list[str] = []
    if not any(gt_frames):
        warnings.append("No ground-truth tracking annotations were provided.")
    if not any(pred_frames):
        warnings.append("No tracking predictions were provided.")

    total_gt = 0
    total_pred = 0
    tp_total = 0
    fp_total = 0
    fn_total = 0
    matched_ious: list[float] = []

    previous_gt_to_pred: dict[int, int] = {}
    gt_matched_frames: dict[int, list[int]] = defaultdict(list)

    for frame_index, (gt_items, pred_items) in enumerate(zip(gt_frames, pred_frames, strict=False)):
        gt_norm = [_normalize_tracking_item(item) for item in gt_items]
        pred_norm = [_normalize_tracking_item(item) for item in pred_items]
        total_gt += len(gt_norm)
        total_pred += len(pred_norm)

        # Greedy matching by IoU.
        pairs: list[tuple[float, int, int]] = []
        for gi, (_gt_id, gt_box) in enumerate(gt_norm):
            for pi, (_pred_id, pred_box) in enumerate(pred_norm):
                value = iou(gt_box, pred_box)
                if value >= iou_threshold:
                    pairs.append((value, gi, pi))
        pairs.sort(reverse=True)

        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()
        frame_matches: dict[int, int] = {}  # gt index -> pred index
        for _value, gi, pi in pairs:
            if gi in matched_gt_indices or pi in matched_pred_indices:
                continue
            matched_gt_indices.add(gi)
            matched_pred_indices.add(pi)
            frame_matches[gi] = pi
            tp_total += 1
            matched_ious.append(_value)

        fp_total += len(pred_norm) - len(matched_pred_indices)
        fn_total += len(gt_norm) - len(matched_gt_indices)

        # ID switches.
        current_gt_to_pred: dict[int, int] = {}
        for gi, pi in frame_matches.items():
            gt_id = gt_norm[gi][0]
            pred_id = pred_norm[pi][0]
            if gt_id is None or pred_id is None:
                continue
            current_gt_to_pred[gt_id] = pred_id
            if gt_id in previous_gt_to_pred and previous_gt_to_pred[gt_id] != pred_id:
                result.id_switches += 1
            gt_matched_frames[gt_id].append(frame_index)

        previous_gt_to_pred.update(current_gt_to_pred)

    # Fragmentation: gaps in matched frames for each GT identity.
    fragments = 0
    for frames in gt_matched_frames.values():
        frames_sorted = sorted(set(frames))
        for index in range(1, len(frames_sorted)):
            if frames_sorted[index] - frames_sorted[index - 1] > 1:
                fragments += 1
    result.fragments = fragments

    # Mostly tracked / mostly lost: fraction of each GT track's lifetime matched.
    gt_lifetime: dict[Any, int] = defaultdict(int)
    for gt_items in gt_frames:
        for gt_id, _box in (_normalize_tracking_item(item) for item in gt_items):
            if gt_id is not None:
                gt_lifetime[gt_id] += 1
    for gt_id, lifetime in gt_lifetime.items():
        matched_count = len(set(gt_matched_frames.get(gt_id, [])))
        ratio = matched_count / lifetime if lifetime else 0.0
        if ratio >= 0.8:
            result.mostly_tracked += 1
        elif ratio < 0.2:
            result.mostly_lost += 1
        else:
            result.partially_tracked += 1

    result.true_positives = tp_total
    result.false_positives = fp_total
    result.false_negatives = fn_total
    result.total_ground_truth = total_gt
    result.total_predictions = total_pred
    result.mota = (
        (1.0 - (fn_total + fp_total + result.id_switches) / total_gt) if total_gt > 0 else 0.0
    )
    result.motp = (sum(matched_ious) / len(matched_ious)) if matched_ious else 0.0

    # IDF1 using identity overlap. Pair counts come from the same per-frame
    # IoU matches used above. IDFN and IDFP include every ground-truth and
    # prediction box, including boxes that were never matched spatially.
    pair_counts: dict[tuple[Any, Any], int] = defaultdict(int)
    for _frame_index, (gt_items, pred_items) in enumerate(
        zip(gt_frames, pred_frames, strict=False)
    ):
        gt_norm = [_normalize_tracking_item(item) for item in gt_items]
        pred_norm = [_normalize_tracking_item(item) for item in pred_items]
        pairs = []
        for gi, (_gt_id, gt_box) in enumerate(gt_norm):
            for pi, (_pred_id, pred_box) in enumerate(pred_norm):
                value = iou(gt_box, pred_box)
                if value >= iou_threshold:
                    pairs.append((value, gi, pi))
        pairs.sort(reverse=True)
        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()
        for _value, gi, pi in pairs:
            if gi in matched_gt_indices or pi in matched_pred_indices:
                continue
            matched_gt_indices.add(gi)
            matched_pred_indices.add(pi)
            gt_id = gt_norm[gi][0]
            pred_id = pred_norm[pi][0]
            if gt_id is not None and pred_id is not None:
                pair_counts[(gt_id, pred_id)] += 1

    idtp = _assign_identities(pair_counts)
    idfn = total_gt - idtp
    idfp = total_pred - idtp
    denominator = 2 * idtp + idfp + idfn
    result.id_true_positives = idtp
    result.id_false_positives = idfp
    result.id_false_negatives = idfn
    result.id_precision = idtp / (idtp + idfp) if (idtp + idfp) > 0 else 0.0
    result.id_recall = idtp / (idtp + idfn) if (idtp + idfn) > 0 else 0.0
    result.idf1 = (2 * idtp / denominator) if denominator > 0 else 0.0
    if total_gt > 0 and idtp < total_gt:
        warnings.append(
            f"Identity coverage is {idtp}/{total_gt} ground-truth boxes; IDF1 is low "
            "and must not be read as identity accuracy on its own."
        )
    result.warnings = warnings
    return result


def _assign_identities(pair_counts: Mapping[tuple[Any, Any], int]) -> int:
    """Return the maximum total identity overlap for a one-to-one ID assignment.

    Uses the Hungarian algorithm when SciPy is available and falls back to a
    greedy assignment otherwise. Identities without any matched frame get zero
    overlap; the assignment maximises IDTP.
    """
    if not pair_counts:
        return 0
    gt_ids: list[Any] = []
    pred_ids: list[Any] = []
    for gt_id, pred_id in pair_counts:
        if gt_id not in gt_ids:
            gt_ids.append(gt_id)
        if pred_id not in pred_ids:
            pred_ids.append(pred_id)
    matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    gt_index = {gt_id: index for index, gt_id in enumerate(gt_ids)}
    pred_index = {pred_id: index for index, pred_id in enumerate(pred_ids)}
    for (gt_id, pred_id), count in pair_counts.items():
        matrix[gt_index[gt_id], pred_index[pred_id]] = float(count)
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-matrix)
        return int(sum(int(matrix[row, col]) for row, col in zip(rows, cols, strict=True)))
    except ImportError:
        pass
    sorted_pairs = sorted(pair_counts.items(), key=lambda item: item[1], reverse=True)
    used_gt: set[Any] = set()
    used_pred: set[Any] = set()
    idtp = 0
    for (gt_id, pred_id), count in sorted_pairs:
        if gt_id in used_gt or pred_id in used_pred:
            continue
        used_gt.add(gt_id)
        used_pred.add(pred_id)
        idtp += count
    return int(idtp)


# Aliases for likely names.
detection_iou = iou
box_iou = iou
compute_iou = iou
intersection_over_union = iou
compute_precision_recall_f1 = precision_recall_f1
prf1 = precision_recall_f1
DetectionMetrics = DetectionEvaluationResult
TrackingMetrics = TrackingEvaluationResult
evaluate_detection = evaluate_detections
evaluate_tracks = evaluate_tracking
calculate_tracking_metrics = evaluate_tracking
calculate_detection_metrics = evaluate_detections
mAP = mean_average_precision
map_score = mean_average_precision
ap = average_precision
average_precision_score = average_precision
