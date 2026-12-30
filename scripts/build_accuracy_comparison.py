"""Build detector comparison and refinement statistics for sampled frames."""

from __future__ import annotations

import json
from pathlib import Path

from src.annotation.quality_control import check_annotations
from src.annotation.refinement import _iou

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
ANNOTATION_DIR = MISSION_DIR / "annotation"
AI_DIR = ANNOTATION_DIR / "ai_pseudo_labels"
RT_DIR = ANNOTATION_DIR / "rtdetr_pseudo_labels"
REFINE_DIR = ANNOTATION_DIR / "refined"
DETECTION_DIR = MISSION_DIR / "detection"


def count_annotations(payload: dict) -> int:
    return sum(len(f.get("annotations", [])) for f in payload.get("frames", []))


def agreement_stats(rf_payload: dict, rt_payload: dict) -> dict:
    rt_by_frame = {int(f["frame_index"]): f for f in rt_payload["frames"]}
    matched = 0
    rf_total = 0
    rt_total = 0
    ious = []
    for rf_frame in rf_payload["frames"]:
        fi = int(rf_frame["frame_index"])
        rt_frame = rt_by_frame.get(fi, {})
        rf_anns = rf_frame.get("annotations", [])
        rt_anns = rt_frame.get("annotations", [])
        rf_total += len(rf_anns)
        rt_total += len(rt_anns)
        used_rt = set()
        for rf_ann in rf_anns:
            best_iou = 0.5
            best_j = -1
            for j, rt_ann in enumerate(rt_anns):
                if j in used_rt:
                    continue
                if rf_ann.get("label") != rt_ann.get("label"):
                    continue
                v = _iou(rf_ann.get("box", []), rt_ann.get("box", []))
                if v >= best_iou:
                    best_iou = v
                    best_j = j
            if best_j >= 0:
                used_rt.add(best_j)
                matched += 1
                ious.append(best_iou)
    return {
        "rf_total": rf_total,
        "rt_total": rt_total,
        "matched_same_class_iou_ge_0.5": matched,
        "mean_matched_iou": (sum(ious) / len(ious)) if ious else 0.0,
        "rf_only": rf_total - matched,
        "rt_only": rt_total - matched,
    }


def refinement_stats(refine_payload: dict) -> dict:
    statuses = {"confirmed": 0, "unconfirmed": 0, "added_from_secondary": 0}
    reasons = refine_payload.get("reasons", [])
    for r in reasons:
        action = r.get("action")
        if action == "confirmed":
            statuses["confirmed"] += 1
        elif action == "kept_unconfirmed":
            statuses["unconfirmed"] += 1
        elif action == "added_secondary":
            statuses["added_from_secondary"] += 1
    return statuses


def main() -> None:
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for ai_path in sorted(AI_DIR.glob("*_ai_pseudo_labels.json")):
        stem = ai_path.name.replace("_ai_pseudo_labels.json", "")
        rt_path = RT_DIR / f"{stem}_rtdetr_pseudo_labels.json"
        refine_path = REFINE_DIR / f"{stem}_refined.json"
        if not rt_path.exists() or not refine_path.exists():
            continue
        rf_payload = json.loads(ai_path.read_text(encoding="utf-8"))
        rt_payload = json.loads(rt_path.read_text(encoding="utf-8"))
        refine_payload = json.loads(refine_path.read_text(encoding="utf-8"))

        qc = check_annotations(rf_payload["frames"], width=rf_payload["width"], height=rf_payload["height"])
        stats = agreement_stats(rf_payload, rt_payload)
        rstats = refinement_stats(refine_payload)
        refined_total = count_annotations({"frames": refine_payload.get("frames", [])})
        entry = {
            "video": rf_payload["video"],
            "video_sha256": rf_payload["video_sha256"],
            "frames_sampled": len(rf_payload["sampled_frame_indices"]),
            "rf_detr_annotations": count_annotations(rf_payload),
            "rtdetr_annotations": count_annotations(rt_payload),
            "refined_annotations": refined_total,
            "agreement": stats,
            "refinement_statuses": rstats,
            "rf_quality_control": {
                "passed": qc.passed,
                "issue_count": len(qc.issues),
                "issues_by_type": {},
            },
        }
        # Count issue types.
        from collections import Counter

        entry["rf_quality_control"]["issues_by_type"] = dict(Counter(i.issue_type for i in qc.issues))
        results.append(entry)

    # Write JSON.
    out_json = DETECTION_DIR / "detector_comparison.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write markdown.
    lines = [
        "# Detector Comparison - Sampled Annotation Frames",
        "",
        "Comparison of RF-DETR Nano (default) vs RT-DETRv2 on the 40 sampled frames per video.",
        "These are AI pseudo-labels, not verified ground truth. No accuracy metrics are claimed.",
        "",
        "| Video | RF-DETR | RT-DETRv2 | Matched (IoU>=0.5) | RF-only | RT-only | Refined |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["agreement"]
        lines.append(
            f"| {r['video']} | {a['rf_total']} | {a['rt_total']} | {a['matched_same_class_iou_ge_0.5']} | "
            f"{a['rf_only']} | {a['rt_only']} | {r['refined_annotations']} |"
        )
    lines.append("")
    lines.append("## Refinement status totals")
    for r in results:
        lines.append(f"- {r['video']}: {r['refinement_statuses']}")
    lines.append("")
    lines.append("## Quality control (RF pseudo-labels)")
    for r in results:
        qc = r["rf_quality_control"]
        lines.append(f"- {r['video']}: passed={qc['passed']}, issues={qc['issue_count']}, {qc['issues_by_type']}")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("- RF-DETR Nano produces more detections on average; RT-DETRv2 is more conservative.")
    lines.append("- Cross-model agreement is moderate; disagreements are preserved as separate provenance, not merged silently.")
    lines.append("- No ground truth exists, so precision/recall/F1 are not reported.")
    (DETECTION_DIR / "detector_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
