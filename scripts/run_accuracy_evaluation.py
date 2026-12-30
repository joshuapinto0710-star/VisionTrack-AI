"""Run detection/tracking/counting evaluation when ground truth is available.

Uses the sampled frames and AI pseudo-labels as the prediction cache. If a
ground-truth template has been filled (non-empty annotations), metrics are
computed per frame and aggregated. Otherwise the script reports that ground
truth is missing and exits without fabricating numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.ground_truth import load_ground_truth
from src.evaluation.metrics import evaluate_detections

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
ANNOTATION_DIR = MISSION_DIR / "annotation"
AI_DIR = ANNOTATION_DIR / "ai_pseudo_labels"
GT_DIR = ANNOTATION_DIR / "ground_truth_templates"
OUT_DIR = MISSION_DIR / "detection"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for ai_path in sorted(AI_DIR.glob("*_ai_pseudo_labels.json")):
        stem = ai_path.name.replace("_ai_pseudo_labels.json", "")
        gt_path = GT_DIR / f"{stem}_ground_truth_template.json"
        ai_payload = json.loads(ai_path.read_text(encoding="utf-8"))
        gt_raw = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
        # Detect filled templates: any frame with non-empty annotations.
        filled = any(
            len(f.get("annotations", [])) > 0 for f in gt_raw.get("frames", [])
        )
        entry = {
            "video": ai_payload["video"],
            "frames_sampled": len(ai_payload["sampled_frame_indices"]),
            "ground_truth_filled": filled,
        }
        if not filled:
            entry["status"] = "no_ground_truth"
            entry["message"] = "Template is empty; fill annotations to compute metrics."
            results.append(entry)
            print(f"{ai_payload['video']}: no ground truth (skipped)")
            continue

        # Build per-frame ground truth and predictions from caches.
        gt_dataset = load_ground_truth(gt_path)
        gt_by_frame = {f.frame_index: f for f in gt_dataset.frames}
        ai_by_frame = {int(f["frame_index"]): f for f in ai_payload["frames"]}

        agg_tp = agg_fp = agg_fn = 0
        per_frame = []
        for fi in ai_payload["sampled_frame_indices"]:
            preds = [
                (a["box"][0], a["box"][1], a["box"][2], a["box"][3], a["label"], a.get("confidence", 1.0))
                for a in ai_by_frame.get(fi, {}).get("annotations", [])
            ]
            gts = [
                (a["box"][0], a["box"][1], a["box"][2], a["box"][3], a["label"])
                for a in (gt_by_frame.get(fi).annotations if fi in gt_by_frame else [])
                for a in [a.to_dict() if hasattr(a, "to_dict") else a]
            ] if False else None
            # Simpler: use ground_truth helper
            from src.evaluation.ground_truth import detection_ground_truth_for_frame

            gt_items = detection_ground_truth_for_frame(gt_dataset, fi)
            res = evaluate_detections(preds, gt_items, iou_threshold=0.5)
            agg_tp += res.true_positives
            agg_fp += res.false_positives
            agg_fn += res.false_negatives
            per_frame.append(
                {
                    "frame_index": fi,
                    "tp": res.true_positives,
                    "fp": res.false_positives,
                    "fn": res.false_negatives,
                    "precision": res.precision,
                    "recall": res.recall,
                    "f1": res.f1,
                }
            )
        precision = agg_tp / (agg_tp + agg_fp) if (agg_tp + agg_fp) else 0.0
        recall = agg_tp / (agg_tp + agg_fn) if (agg_tp + agg_fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        entry.update(
            {
                "status": "evaluated",
                "aggregate": {
                    "true_positives": agg_tp,
                    "false_positives": agg_fp,
                    "false_negatives": agg_fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                },
                "per_frame": per_frame,
            }
        )
        results.append(entry)
        print(f"{ai_payload['video']}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

    (OUT_DIR / "accuracy_evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("Wrote", OUT_DIR / "accuracy_evaluation_results.json")


if __name__ == "__main__":
    main()
