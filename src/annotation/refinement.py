"""Cross-model refinement for AI-generated annotations.

When a second detector is available, this module compares predictions from the
primary model with predictions from a secondary model and records:
- Original predictions.
- Refined predictions.
- Reasons for refinement.
- Confidence before and after refinement.
- Model versions used.

The decision strategy is deliberately conservative:
- High-agreement boxes keep the primary prediction.
- A secondary-only box is kept only if the secondary confidence is high.
- A primary-only box is kept but flagged as "unconfirmed".
- The majority prediction is never treated as ground truth.

The original predictions are never overwritten silently; the refined output is
a separate file with explicit provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.annotation.quality_control import _iou

AGREEMENT_IOU_THRESHOLD = 0.5
SECONDARY_KEEP_CONFIDENCE = 0.5


@dataclass
class RefinementResult:
    """Result of refining one frame's annotations against a second model."""

    frame_index: int
    original_annotations: list[dict[str, Any]] = field(default_factory=list)
    refined_annotations: list[dict[str, Any]] = field(default_factory=list)
    reasons: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "original_annotations": self.original_annotations,
            "refined_annotations": self.refined_annotations,
            "reasons": self.reasons,
        }


def refine_frame_annotations(
    original_annotations: list[dict[str, Any]],
    secondary_annotations: list[dict[str, Any]],
    *,
    primary_model: str = "primary",
    secondary_model: str = "secondary",
    agreement_iou: float = AGREEMENT_IOU_THRESHOLD,
    secondary_keep_confidence: float = SECONDARY_KEEP_CONFIDENCE,
    frame_index: int = 0,
) -> RefinementResult:
    """Refine one frame's annotations using a second model's predictions."""
    result = RefinementResult(
        frame_index=frame_index,
        original_annotations=[dict(a) for a in original_annotations],
    )
    matched_secondary: set[int] = set()
    refined: list[dict[str, Any]] = []

    for original in original_annotations:
        original_box = original.get("box", [])
        original_label = original.get("label")
        original_conf = float(original.get("confidence", 0.0))
        best_index = -1
        best_iou = agreement_iou
        for index, secondary in enumerate(secondary_annotations):
            if index in matched_secondary:
                continue
            if secondary.get("label") != original_label:
                continue
            value = _iou(original_box, secondary.get("box", []))
            if value >= best_iou:
                best_iou = value
                best_index = index

        if best_index >= 0:
            matched_secondary.add(best_index)
            secondary = secondary_annotations[best_index]
            secondary_conf = float(secondary.get("confidence", 0.0))
            refined_confidence = max(original_conf, secondary_conf)
            refined_item = dict(original)
            refined_item["confidence"] = refined_confidence
            refined_item["refinement"] = {
                "status": "confirmed",
                "models": [primary_model, secondary_model],
                "agreement_iou": round(best_iou, 4),
                "confidence_before": original_conf,
                "confidence_after": refined_confidence,
                "reason": "Primary and secondary models agree.",
            }
            refined.append(refined_item)
            result.reasons.append(
                {
                    "action": "confirmed",
                    "label": original_label,
                    "agreement_iou": round(best_iou, 4),
                    "reason": "Primary and secondary models agree.",
                }
            )
        else:
            refined_item = dict(original)
            refined_item["refinement"] = {
                "status": "unconfirmed",
                "models": [primary_model],
                "confidence_before": original_conf,
                "confidence_after": original_conf,
                "reason": "No matching prediction from the secondary model.",
            }
            refined.append(refined_item)
            result.reasons.append(
                {
                    "action": "kept_unconfirmed",
                    "label": original_label,
                    "reason": "No matching prediction from the secondary model.",
                }
            )

    # Secondary-only detections above the confidence threshold are added but
    # explicitly marked as secondary-sourced.
    for index, secondary in enumerate(secondary_annotations):
        if index in matched_secondary:
            continue
        confidence = float(secondary.get("confidence", 0.0))
        if confidence < secondary_keep_confidence:
            continue
        new_item = dict(secondary)
        new_item["annotation_source"] = "ai_refined_secondary"
        new_item["refinement"] = {
            "status": "added_from_secondary",
            "models": [secondary_model],
            "confidence_before": confidence,
            "confidence_after": confidence,
            "reason": (
                "Secondary model detected an object above the keep threshold "
                "that the primary model missed."
            ),
        }
        refined.append(new_item)
        result.reasons.append(
            {
                "action": "added_secondary",
                "label": secondary.get("label"),
                "confidence": confidence,
                "reason": "Secondary-only detection above keep threshold.",
            }
        )

    result.refined_annotations = refined
    return result


def refine_annotations(
    original_frames: list[dict[str, Any]],
    secondary_frames: list[dict[str, Any]],
    *,
    primary_model: str = "primary",
    secondary_model: str = "secondary",
    agreement_iou: float = AGREEMENT_IOU_THRESHOLD,
    secondary_keep_confidence: float = SECONDARY_KEEP_CONFIDENCE,
) -> dict[str, Any]:
    """Refine annotations for all frames and return a structured payload.

    ``original_frames`` and ``secondary_frames`` are lists of frame dicts with
    ``frame_index`` and ``annotations`` keys. Frames are matched by index.
    """
    secondary_by_frame = {int(frame.get("frame_index", 0)): frame for frame in secondary_frames}
    refined_frames: list[dict[str, Any]] = []
    all_reasons: list[dict[str, Any]] = []

    for frame in original_frames:
        frame_index = int(frame.get("frame_index", 0))
        original_annotations = frame.get("annotations", []) or []
        secondary_frame = secondary_by_frame.get(frame_index, {})
        secondary_annotations = secondary_frame.get("annotations", []) or []
        frame_result = refine_frame_annotations(
            original_annotations,
            secondary_annotations,
            primary_model=primary_model,
            secondary_model=secondary_model,
            agreement_iou=agreement_iou,
            secondary_keep_confidence=secondary_keep_confidence,
            frame_index=frame_index,
        )
        refined_frames.append(
            {
                "frame_index": frame_index,
                "timestamp": frame.get("timestamp"),
                "annotations": frame_result.refined_annotations,
            }
        )
        all_reasons.extend(
            {"frame_index": frame_index, **reason} for reason in frame_result.reasons
        )

    return {
        "frames": refined_frames,
        "reasons": all_reasons,
        "metadata": {
            "primary_model": primary_model,
            "secondary_model": secondary_model,
            "agreement_iou_threshold": agreement_iou,
            "secondary_keep_confidence": secondary_keep_confidence,
            "warning": ("Refined AI pseudo-labels. Cross-model agreement is not ground truth."),
        },
    }
