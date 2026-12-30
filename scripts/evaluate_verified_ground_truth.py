"""Evaluate RF-DETR and (optionally) RT-DETRv2 on human-verified sampled frames.

Run this after reviewing sampled frames in Streamlit. It does not modify any
historical data. Reports are written under
evaluation/real_world_production/accuracy_validation/final_reports/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import load_settings, replace
from src.annotation.verified_review import SampledReviewStore
from src.detection.detector import Detector
from src.evaluation.metrics import evaluate_detections

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
STORE_PATH = MISSION_DIR / "annotation" / "verified_review" / "sampled_review_state.json"
REPORT_DIR = MISSION_DIR / "final_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def annotation_to_gt_dict(ann: Any) -> dict:
    box = ann.box
    return {
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
        "label": ann.label,
    }


def detection_to_pred_dict(det: Any) -> dict:
    return {
        "x1": det.x1,
        "y1": det.y1,
        "x2": det.x2,
        "y2": det.y2,
        "label": det.label,
        "confidence": det.confidence,
    }


def main() -> None:
    settings = load_settings()
    settings.validate()
    store = SampledReviewStore(STORE_PATH)
    reviewed = [r for r in store.records if r.annotations]
    if not reviewed:
        raise SystemExit("No reviewed frames with annotations found.")

    rf_detector = Detector(settings)
    rf_detector.load()

    rt_detector = None
    try:
        from src.detection.rtdetr_detector import RTDetrDetector

        rt_settings = replace(settings, detector_backend="rtdetr")
        rt_detector = RTDetrDetector(rt_settings)
        rt_detector.load()
    except Exception as exc:
        print(f"RT-DETRv2 unavailable: {exc}")

    results: dict[str, Any] = {"frames_evaluated": len(reviewed), "detectors": {}}

    for name, detector in [("rf_detr", rf_detector), ("rtdetr", rt_detector)]:
        if detector is None:
            continue
        all_preds: list[dict] = []
        all_gts: list[dict] = []
        per_video: dict[str, dict] = {}
        for record in reviewed:
            import cv2

            frame = cv2.imread(record.frame_path, cv2.IMREAD_COLOR) if record.frame_path else None
            if frame is None:
                continue
            det_result = detector.detect(frame)
            preds = [detection_to_pred_dict(d) for d in det_result.detections]
            gts = [annotation_to_gt_dict(a) for a in record.annotations]
            # Keep uncertain annotations? Include them as GT for completeness.
            all_preds.append(preds)
            all_gts.append(gts)
            per_video.setdefault(record.video, {"preds": [], "gts": []})
            per_video[record.video]["preds"].append(preds)
            per_video[record.video]["gts"].append(gts)

        # Flatten per-frame lists into one detection set per video for evaluate_detections.
        # evaluate_detections expects predictions and ground_truth sequences aligned by frame?
        # The helper accepts flattened lists; use per-frame evaluation then aggregate counts.
        from src.evaluation.metrics import precision_recall_f1

        agg_tp = agg_fp = agg_fn = 0
        per_class_agg: dict[str, dict] = {}
        per_video_summary: dict[str, Any] = {}
        for video, data in per_video.items():
            v_tp = v_fp = v_fn = 0
            v_gt_count = 0
            v_pred_count = 0
            for preds, gts in zip(data["preds"], data["gts"], strict=True):
                result = evaluate_detections(preds, gts, iou_threshold=0.5)
                v_tp += result.true_positives
                v_fp += result.false_positives
                v_fn += result.false_negatives
                v_gt_count += len(gts)
                v_pred_count += len(preds)
                for cls, info in result.per_class.items():
                    entry = per_class_agg.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0})
                    entry["tp"] += info["true_positives"]
                    entry["fp"] += info["false_positives"]
                    entry["fn"] += info["false_negatives"]
            precision, recall, f1 = precision_recall_f1(v_tp, v_fp, v_fn)
            per_video_summary[video] = {
                "true_positives": v_tp,
                "false_positives": v_fp,
                "false_negatives": v_fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "total_predictions": v_pred_count,
                "total_ground_truth": v_gt_count,
            }
            agg_tp += v_tp
            agg_fp += v_fp
            agg_fn += v_fn

        # mAP across all frames flattened.
        flat_preds = [p for frame_preds in all_preds for p in frame_preds]
        flat_gts = [g for frame_gts in all_gts for g in frame_gts]
        from src.evaluation.metrics import average_precision, mean_average_precision

        classes = sorted({g["label"] for g in flat_gts} | {p["label"] for p in flat_preds})
        per_class_ap = {c: average_precision(flat_preds, flat_gts, 0.5, c) for c in classes}
        mAP = mean_average_precision(flat_preds, flat_gts, 0.5, classes)

        overall_precision, overall_recall, overall_f1 = precision_recall_f1(agg_tp, agg_fp, agg_fn)
        per_class_summary = {}
        for cls, info in per_class_agg.items():
            p, r, f = precision_recall_f1(info["tp"], info["fp"], info["fn"])
            per_class_summary[cls] = {
                "true_positives": info["tp"],
                "false_positives": info["fp"],
                "false_negatives": info["fn"],
                "precision": p,
                "recall": r,
                "f1": f,
                "average_precision": per_class_ap.get(cls, 0.0),
            }

        results["detectors"][name] = {
            "frames_evaluated": len(reviewed),
            "overall": {
                "true_positives": agg_tp,
                "false_positives": agg_fp,
                "false_negatives": agg_fn,
                "precision": overall_precision,
                "recall": overall_recall,
                "f1": overall_f1,
                "mAP_50": mAP,
            },
            "per_class": per_class_summary,
            "per_video": per_video_summary,
        }

    out_path = REPORT_DIR / "verified_ground_truth_evaluation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
