"""Autonomous AI annotation proposal generation.

Combines RF-DETR and RT-DETRv2 predictions with temporal and quality checks.
Clear cases are auto-approved; uncertain cases are flagged for one-time review.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Automated consensus categories for AI-only annotations.
HIGH_CONFIDENCE_CONSENSUS = "high_confidence_consensus"
TEMPORALLY_SUPPORTED = "temporally_supported"
SINGLE_MODEL_DETECTION = "single_model_detection"
CONFLICTING_DETECTION = "conflicting_detection"
LOW_CONFIDENCE_DETECTION = "low_confidence_detection"


@dataclass
class Proposal:
    video: str
    frame_index: int
    box: list[float]
    label: str
    confidence: float
    sources: list[str] = field(default_factory=list)
    track_id: int | None = None
    uncertainty_reasons: list[str] = field(default_factory=list)
    auto_approved: bool = False
    provenance: str = "ai_consensus"
    model_agreement: str = "single_model"
    consensus_category: str = SINGLE_MODEL_DETECTION
    uncertainty_score: float = 1.0
    temporal_support: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _area(box: list[float]) -> float:
    return max(0.0, (box[2] - box[0]) * (box[3] - box[1]))


def classify_uncertainty(
    proposal: Proposal,
    rf_conf: float | None,
    rt_conf: float | None,
    agreement_iou: float,
    frame_width: int,
    frame_height: int,
    confidence_threshold: float = 0.4,
    small_area_ratio: float = 0.005,
) -> list[str]:
    reasons: list[str] = []
    if rf_conf is None or rt_conf is None:
        reasons.append("single_model_detection")
    else:
        if agreement_iou < 0.5:
            reasons.append("model_box_disagreement")
        if rf_conf < confidence_threshold or rt_conf < confidence_threshold:
            reasons.append("low_confidence")
    if proposal.confidence < confidence_threshold:
        reasons.append("low_confidence")
    if _area(proposal.box) / max(1, frame_width * frame_height) < small_area_ratio:
        reasons.append("small_object")
    if proposal.label not in {"person", "car", "truck", "bus", "motorcycle", "bicycle"}:
        reasons.append("unknown_class")
    return sorted(set(reasons))


def generate_proposals_for_frame(
    video: str,
    frame_index: int,
    frame_width: int,
    frame_height: int,
    rf_anns: list[dict[str, Any]],
    rt_anns: list[dict[str, Any]],
    confidence_threshold: float = 0.3,
    temporal_support: bool = False,
    consensus_iou_threshold: float = 0.5,
    conflict_iou_threshold: float = 0.3,
) -> tuple[list[Proposal], list[str]]:
    """Generate AI-only consensus proposals for one frame.

    The two detectors are matched by class and box overlap.  A prediction is
    never treated as confirmed merely because one model is confident; the
    returned ``consensus_category`` records how the two models relate.
    """
    proposals: list[Proposal] = []
    used_rt: set[int] = set()

    def _is_low_confidence(reasons: list[str], confidence: float) -> bool:
        return "low_confidence" in reasons or confidence < confidence_threshold

    # Match RF detections to RT-DETRv2 detections.
    for rfa in rf_anns:
        rf_box = [float(x) for x in rfa.get("box", [0, 0, 0, 0])]
        rf_label = str(rfa.get("label", ""))
        rf_conf = float(rfa.get("confidence", 0.0))

        best_same_iou = 0.0
        best_same_j = -1
        best_any_iou = 0.0
        best_any_j = -1
        best_any_label = ""
        for j, rta in enumerate(rt_anns):
            if j in used_rt:
                continue
            rt_box = [float(x) for x in rta.get("box", [0, 0, 0, 0])]
            rt_label = str(rta.get("label", ""))
            iou = _iou(rf_box, rt_box)
            if iou > best_any_iou:
                best_any_iou = iou
                best_any_j = j
                best_any_label = rt_label
            if rt_label == rf_label and iou > best_same_iou:
                best_same_iou = iou
                best_same_j = j

        if best_same_j >= 0 and best_same_iou >= consensus_iou_threshold:
            rta = rt_anns[best_same_j]
            rt_conf = float(rta.get("confidence", 0.0))
            if rf_conf >= rt_conf:
                merged_box = rf_box
            else:
                merged_box = [float(x) for x in rta.get("box", [0, 0, 0, 0])]
            merged_conf = max(rf_conf, rt_conf)
            p = Proposal(
                video=video,
                frame_index=frame_index,
                box=[float(x) for x in merged_box],
                label=rf_label,
                confidence=merged_conf,
                sources=["rf_detr", "rtdetr"],
                model_agreement="agreed",
            )
            reasons = classify_uncertainty(
                p,
                rf_conf,
                rt_conf,
                best_same_iou,
                frame_width,
                frame_height,
                confidence_threshold=confidence_threshold,
            )
            low_conf = _is_low_confidence(reasons, merged_conf)
            p.uncertainty_reasons = reasons
            p.consensus_category = (
                LOW_CONFIDENCE_DETECTION if low_conf else HIGH_CONFIDENCE_CONSENSUS
            )
            p.temporal_support = temporal_support
            p.auto_approved = p.consensus_category == HIGH_CONFIDENCE_CONSENSUS
            p.uncertainty_score = max(0.0, min(1.0, 1.0 - merged_conf + (0.1 if low_conf else 0.0)))
            proposals.append(p)
            used_rt.add(best_same_j)
        elif best_any_j >= 0 and best_any_iou >= conflict_iou_threshold:
            rta = rt_anns[best_any_j]
            rt_conf = float(rta.get("confidence", 0.0))
            merged_conf = max(rf_conf, rt_conf)
            p = Proposal(
                video=video,
                frame_index=frame_index,
                box=rf_box,
                label=rf_label,
                confidence=merged_conf,
                sources=["rf_detr", "rtdetr"],
                model_agreement="conflicting",
            )
            reasons = classify_uncertainty(
                p,
                rf_conf,
                rt_conf,
                best_any_iou,
                frame_width,
                frame_height,
                confidence_threshold=confidence_threshold,
            )
            if "model_box_disagreement" not in reasons:
                reasons = sorted(set(reasons + ["model_box_disagreement"]))
            if best_any_label != rf_label and "model_class_disagreement" not in reasons:
                reasons = sorted(set(reasons + ["model_class_disagreement"]))
            p.uncertainty_reasons = reasons
            p.consensus_category = CONFLICTING_DETECTION
            p.temporal_support = False
            p.auto_approved = False
            p.uncertainty_score = max(0.0, min(1.0, 1.0 - merged_conf + 0.35))
            proposals.append(p)
            used_rt.add(best_any_j)
        else:
            p = Proposal(
                video=video,
                frame_index=frame_index,
                box=rf_box,
                label=rf_label,
                confidence=rf_conf,
                sources=["rf_detr"],
                model_agreement="single_model",
            )
            reasons = classify_uncertainty(
                p,
                rf_conf,
                None,
                0.0,
                frame_width,
                frame_height,
                confidence_threshold=confidence_threshold,
            )
            low_conf = _is_low_confidence(reasons, rf_conf)
            p.uncertainty_reasons = reasons
            if temporal_support and not low_conf:
                p.consensus_category = TEMPORALLY_SUPPORTED
            elif low_conf:
                p.consensus_category = LOW_CONFIDENCE_DETECTION
            else:
                p.consensus_category = SINGLE_MODEL_DETECTION
            p.temporal_support = temporal_support and not low_conf
            p.auto_approved = False
            bonus = 0.15 if not temporal_support else 0.0
            p.uncertainty_score = max(0.0, min(1.0, 1.0 - rf_conf + bonus))
            proposals.append(p)

    # RT-only detections.
    for j, rta in enumerate(rt_anns):
        if j in used_rt:
            continue
        rt_box = [float(x) for x in rta.get("box", [0, 0, 0, 0])]
        rt_label = str(rta.get("label", ""))
        rt_conf = float(rta.get("confidence", 0.0))

        conflict = False
        conflict_iou = 0.0
        conflict_label = ""
        for rfa in rf_anns:
            rf_box = [float(x) for x in rfa.get("box", [0, 0, 0, 0])]
            iou = _iou(rt_box, rf_box)
            if iou > conflict_iou:
                conflict_iou = iou
                conflict_label = str(rfa.get("label", ""))
        if conflict_iou >= conflict_iou_threshold:
            conflict = True

        p = Proposal(
            video=video,
            frame_index=frame_index,
            box=rt_box,
            label=rt_label,
            confidence=rt_conf,
            sources=["rtdetr"],
            model_agreement="conflicting" if conflict else "single_model",
        )
        reasons = classify_uncertainty(
            p,
            None,
            rt_conf,
            0.0,
            frame_width,
            frame_height,
            confidence_threshold=confidence_threshold,
        )
        if conflict:
            if "model_box_disagreement" not in reasons:
                reasons = sorted(set(reasons + ["model_box_disagreement"]))
            class_disagreement = conflict_label and conflict_label != rt_label
            if class_disagreement and "model_class_disagreement" not in reasons:
                reasons = sorted(set(reasons + ["model_class_disagreement"]))
        low_conf = _is_low_confidence(reasons, rt_conf)
        p.uncertainty_reasons = reasons
        if conflict:
            p.consensus_category = CONFLICTING_DETECTION
        elif temporal_support and not low_conf:
            p.consensus_category = TEMPORALLY_SUPPORTED
        elif low_conf:
            p.consensus_category = LOW_CONFIDENCE_DETECTION
        else:
            p.consensus_category = SINGLE_MODEL_DETECTION
        p.temporal_support = temporal_support and not conflict and not low_conf
        p.auto_approved = False
        p.uncertainty_score = max(0.0, min(1.0, 1.0 - rt_conf + (0.35 if conflict else 0.15)))
        proposals.append(p)

    # Remove duplicate detections.
    kept: list[Proposal] = []
    removed_indices: set[int] = set()
    for i in range(len(proposals)):
        if i in removed_indices:
            continue
        for k in range(i + 1, len(proposals)):
            same_label = proposals[k].label == proposals[i].label
            high_overlap = _iou(proposals[i].box, proposals[k].box) > 0.8
            if same_label and high_overlap:
                removed_indices.add(k)
        kept.append(proposals[i])
    proposals = kept

    # Basic per-box validity checks.
    for p in proposals:
        x1, y1, x2, y2 = p.box
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > frame_width or y2 > frame_height:
            if "invalid_box" not in p.uncertainty_reasons:
                p.uncertainty_reasons.append("invalid_box")
            p.auto_approved = False
            if p.consensus_category == HIGH_CONFIDENCE_CONSENSUS:
                p.consensus_category = CONFLICTING_DETECTION
            p.uncertainty_score = max(p.uncertainty_score, 0.5)

    return proposals, []


def run_autonomous_annotation(
    mission_dir: Path,
    confidence_threshold: float = 0.3,
    resume: bool = False,
) -> dict[str, Any]:
    """Process cached detector predictions into AI-only consensus annotations.

    No human review is required or created.  Uncertain detections are retained
    with their uncertainty category and score.
    """
    annotation_dir = mission_dir / "annotation"
    ai_dir = annotation_dir / "ai_pseudo_labels"
    auto_dir = annotation_dir / "autonomous"
    auto_dir.mkdir(parents=True, exist_ok=True)

    all_proposals: list[dict[str, Any]] = []
    auto_approved_count = 0
    category_counts: dict[str, int] = {}
    videos_processed = 0

    for ai_path in sorted(ai_dir.glob("*_ai_pseudo_labels.json")):
        stem = ai_path.name.replace("_ai_pseudo_labels.json", "")
        out_path = auto_dir / f"{stem}_proposals.json"
        if resume and out_path.exists():
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            video_proposals = payload.get("proposals", [])
            payload_video = payload.get("video", "")
        else:
            payload = json.loads(ai_path.read_text(encoding="utf-8"))
            video = payload["video"]
            width = int(payload.get("width", 1280))
            height = int(payload.get("height", 720))
            rt_path = annotation_dir / "rtdetr_pseudo_labels" / f"{stem}_rtdetr_pseudo_labels.json"
            if rt_path.exists():
                rt_payload = json.loads(rt_path.read_text(encoding="utf-8"))
            else:
                rt_payload = {"frames": []}
            rt_by_frame = {int(f["frame_index"]): f for f in rt_payload.get("frames", [])}
            ai_by_frame = {int(f["frame_index"]): f for f in payload.get("frames", [])}

            video_proposals = []
            frame_indices = payload.get("sampled_frame_indices", [])
            # First pass: per-frame consensus without temporal information.
            for fi in frame_indices:
                rf_anns = ai_by_frame.get(fi, {}).get("annotations", [])
                rt_anns = rt_by_frame.get(fi, {}).get("annotations", [])
                proposals, _ = generate_proposals_for_frame(
                    video=video,
                    frame_index=fi,
                    frame_width=width,
                    frame_height=height,
                    rf_anns=rf_anns,
                    rt_anns=rt_anns,
                    confidence_threshold=confidence_threshold,
                    temporal_support=False,
                )
                for p in proposals:
                    video_proposals.append(p.to_dict())

            # Second pass: temporal support across neighbouring sampled frames.
            by_frame: dict[int, list[dict[str, Any]]] = {}
            for item in video_proposals:
                by_frame.setdefault(int(item["frame_index"]), []).append(item)
            ordered_frames = sorted(by_frame)
            for idx, fi in enumerate(ordered_frames):
                neighbours = []
                if idx > 0:
                    neighbours.append(ordered_frames[idx - 1])
                if idx + 1 < len(ordered_frames):
                    neighbours.append(ordered_frames[idx + 1])
                for prop in by_frame[fi]:
                    supported = False
                    for nfi in neighbours:
                        for other in by_frame.get(nfi, []):
                            if (
                                other.get("label") == prop.get("label")
                                and _iou(
                                    list(prop.get("box", [0, 0, 0, 0])),
                                    list(other.get("box", [0, 0, 0, 0])),
                                )
                                >= 0.5
                            ):
                                supported = True
                                break
                        if supported:
                            break
                    if supported and prop.get("consensus_category") in {
                        SINGLE_MODEL_DETECTION,
                        LOW_CONFIDENCE_DETECTION,
                    }:
                        prop["temporal_support"] = True
                        prop["consensus_category"] = TEMPORALLY_SUPPORTED
                        prop["model_agreement"] = prop.get("model_agreement", "single_model")
                        conf = float(prop.get("confidence", 0.0))
                        prop["uncertainty_score"] = max(0.0, min(1.0, 1.0 - conf + 0.05))
                    elif supported:
                        prop["temporal_support"] = True

            out_payload = {
                "video": video,
                "proposals": video_proposals,
                "metadata": {
                    "annotation_source": "ai_consensus",
                    "human_review_required": False,
                    "confidence_threshold": confidence_threshold,
                },
            }
            out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
            payload_video = video

        for item in video_proposals:
            item.setdefault("video", payload_video)
            all_proposals.append(item)
            if item.get("auto_approved"):
                auto_approved_count += 1
            cat = item.get("consensus_category", "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1
        videos_processed += 1

    summary = {
        "videos_processed": videos_processed,
        "total_proposals": len(all_proposals),
        "auto_approved": auto_approved_count,
        "review_cases_created": 0,
        "human_review_required": False,
        "category_counts": category_counts,
        "consensus_method": "rf_detr_plus_rtdetr_v2",
    }
    summary_path = auto_dir / "autonomous_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    uncertainty_report = {
        "total_proposals": len(all_proposals),
        "category_counts": category_counts,
        "rules": {
            "high_confidence_consensus": (
                "Both detectors agree on class and box overlap >= 0.5 with sufficient confidence."
            ),
            "temporally_supported": "A detection is supported by a neighbouring sampled frame.",
            "single_model_detection": "Only one detector found the object.",
            "conflicting_detection": "Detectors disagree on class or position.",
            "low_confidence_detection": "Confidence or consistency is insufficient.",
        },
        "note": "AI consensus and pseudo-labels are not independent human-verified ground truth.",
    }
    (auto_dir / "uncertainty_report.json").write_text(
        json.dumps(uncertainty_report, indent=2), encoding="utf-8"
    )
    return summary
