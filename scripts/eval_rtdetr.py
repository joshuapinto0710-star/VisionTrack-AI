import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT))

os.environ["VT_DEVICE"] = "cpu"
os.environ["VT_DETECTOR_BACKEND"] = "rtdetr"
from config.settings import load_settings
from src.annotation.generator import generate_annotations_from_frames
from src.annotation.quality_control import check_annotations
from src.detection.rtdetr_detector import RTDetrDetector

settings = load_settings()
detector = RTDetrDetector(settings)

videos = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

def sample_frames(path, n=30):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    idxs = sorted(set(min(int(total * i / n), total-1) for i in range(n)))
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if ok and f is not None:
            frames.append((idx, f))
    cap.release()
    return frames, total, fps

all_results = {}
for name in videos:
    print(f"\n=== {name} ===", flush=True)
    path = SAMPLES / name
    frames, total, fps = sample_frames(path, n=30)
    print(f"sampled {len(frames)} frames", flush=True)

    det_stats = {
        "video": name,
        "frames_sampled": len(frames),
        "total_frames": total,
        "fps": fps,
        "total_detections": 0,
        "detections_per_class": defaultdict(int),
        "empty_frames": 0,
        "inference_ms_list": [],
        "per_frame": [],
    }
    sampled_frames_list = []
    for (idx, frame) in frames:
        r = detector.detect(frame)
        det_stats["total_detections"] += r.total_detections
        det_stats["inference_ms_list"].append(r.inference_ms)
        if r.total_detections == 0:
            det_stats["empty_frames"] += 1
        for d in r.detections:
            det_stats["detections_per_class"][d.label] += 1
        det_stats["per_frame"].append({
            "frame_index": idx,
            "n_det": r.total_detections,
            "inference_ms": r.inference_ms,
            "classes": [d.label for d in r.detections],
            "confidences": [round(d.confidence,3) for d in r.detections],
        })
        sampled_frames_list.append(frame)

    det_stats["detections_per_class"] = dict(det_stats["detections_per_class"])
    ms = det_stats["inference_ms_list"]
    det_stats["avg_inference_ms"] = round(float(np.mean(ms)),2) if ms else 0.0
    det_stats["median_inference_ms"] = round(float(np.median(ms)),2) if ms else 0.0
    det_stats["p95_inference_ms"] = round(float(np.percentile(ms,95)),2) if ms else 0.0
    det_stats["min_inference_ms"] = round(float(np.min(ms)),2) if ms else 0.0
    det_stats["max_inference_ms"] = round(float(np.max(ms)),2) if ms else 0.0
    det_stats["avg_detections_per_frame"] = round(det_stats["total_detections"]/len(frames),3) if frames else 0.0

    ann_frames, ann_total = generate_annotations_from_frames(
        sampled_frames_list, detector, fps=fps, model_version="rtdetr-v2-r18vd",
        annotation_source="ai_pseudo_label")
    ann_path = OUT / f"{Path(name).stem.replace(' ','_')}_rtdetr_annotations.json"
    payload = {
        "schema_version": "1.0",
        "video": name,
        "width": frames[0][1].shape[1],
        "height": frames[0][1].shape[0],
        "fps": fps,
        "frames": ann_frames,
        "metadata": {
            "annotation_source": "ai_pseudo_label",
            "model_name": "rtdetr-v2-r18vd",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "warning": "AI-generated pseudo-labels. Not human-verified ground truth.",
            "sampled": True,
            "n_frames": len(frames),
        },
    }
    ann_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"annotations: {ann_total} boxes", flush=True)

    qc_report = check_annotations(ann_frames, width=frames[0][1].shape[1], height=frames[0][1].shape[0])
    qc_path = OUT / f"{Path(name).stem.replace(' ','_')}_rtdetr_qc.json"
    qc_path.write_text(json.dumps(qc_report.to_dict(), indent=2), encoding="utf-8")
    print(f"QC: {len(qc_report.issues)} issues, passed={qc_report.passed}", flush=True)

    all_results[name] = {
        "detection": det_stats,
        "annotation_file": str(ann_path),
        "qc_file": str(qc_path),
        "qc_issue_count": len(qc_report.issues),
        "qc_passed": qc_report.passed,
    }

out_path = OUT / "rtdetr_evaluation.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved {out_path}", flush=True)
print(json.dumps({k: {"det_total": v["detection"]["total_detections"], "avg_ms": v["detection"]["avg_inference_ms"], "empty": v["detection"]["empty_frames"]} for k,v in all_results.items()}, indent=2))
