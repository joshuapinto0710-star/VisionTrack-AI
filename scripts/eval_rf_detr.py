import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from collections import defaultdict

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation"
OUT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("VT_DEVICE", "cpu")
from config.settings import load_settings
from src.analytics.counter import CountingLine, ObjectCounter
from src.annotation.generator import generate_annotations_from_frames
from src.annotation.quality_control import check_annotations
from src.detection.detector import Detector
from src.tracking.tracker import Tracker

settings = load_settings()
detector = Detector(settings)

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
    print(f"\n=== {name} ===")
    path = SAMPLES / name
    frames, total, fps = sample_frames(path, n=30)
    print(f"sampled {len(frames)} frames, total {total}, fps {fps}")

    # Detection stats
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
    sampled_track_ids = None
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

    # Annotations (RF-DETR) - generate for sampled frames
    ann_frames, ann_total = generate_annotations_from_frames(
        sampled_frames_list, detector, fps=fps, model_version="rf-detr-nano",
        annotation_source="ai_pseudo_label")
    ann_path = OUT / f"{Path(name).stem.replace(' ','_')}_rf_detr_annotations.json"
    import json as _j
    payload = {
        "schema_version": "1.0",
        "video": name,
        "width": frames[0][1].shape[1],
        "height": frames[0][1].shape[0],
        "fps": fps,
        "frames": ann_frames,
        "metadata": {
            "annotation_source": "ai_pseudo_label",
            "model_name": "rf-detr-nano",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "warning": "AI-generated pseudo-labels. Not human-verified ground truth.",
            "sampled": True,
            "n_frames": len(frames),
        },
    }
    ann_path.write_text(_j.dumps(payload, indent=2), encoding="utf-8")
    print(f"annotations: {ann_total} boxes -> {ann_path}")

    # QC on annotations
    qc_report = check_annotations(ann_frames, width=frames[0][1].shape[1], height=frames[0][1].shape[0])
    qc_path = OUT / f"{Path(name).stem.replace(' ','_')}_rf_detr_qc.json"
    qc_path.write_text(_j.dumps(qc_report.to_dict(), indent=2), encoding="utf-8")
    print(f"QC: {len(qc_report.issues)} issues, passed={qc_report.passed}")

    # Tracking + counting on first 300 frames
    track_stats = {}
    cap = cv2.VideoCapture(str(path))
    tracker = Tracker(settings, frame_rate=round(fps) if fps>0 else None)
    counter = ObjectCounter(counting_line=CountingLine((0, frames[0][1].shape[0]//2), (frames[0][1].shape[1], frames[0][1].shape[0]//2)), trajectory_limit=30)
    n_proc = 0
    t0 = time.perf_counter()
    total_det = 0
    while n_proc < 300:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        r = detector.detect(frame)
        tracks = tracker.update(r.detections)
        counter.process(tracks)
        total_det += r.total_detections
        n_proc += 1
    proc_time = time.perf_counter() - t0
    cap.release()
    tracker.close()
    # track length stats
    track_lengths = [len(t.boxes) for t in tracker.tracks] if False else []
    # tracker already closed; recompute from counter trajectories
    traj_lens = [len(v) for v in counter.trajectories.values()]
    track_stats = {
        "frames_processed": n_proc,
        "processing_seconds": round(proc_time,2),
        "processing_fps": round(n_proc/proc_time,2) if proc_time>0 else 0.0,
        "total_detections": total_det,
        "avg_detections_per_frame": round(total_det/n_proc,3) if n_proc else 0.0,
        "unique_tracks": counter.total_unique,
        "unique_counts_by_class": counter.unique_counts,
        "track_trajectory_lengths": {
            "min": int(min(traj_lens)) if traj_lens else 0,
            "max": int(max(traj_lens)) if traj_lens else 0,
            "mean": round(float(np.mean(traj_lens)),2) if traj_lens else 0.0,
            "median": round(float(np.median(traj_lens)),2) if traj_lens else 0.0,
        },
        "num_trajectories": len(traj_lens),
        "in_count": counter.in_count,
        "out_count": counter.out_count,
        "total_crossings": counter.total_crossings,
        "directional_counts": counter.directional_counts,
        "counting_line": counter.counting_line.to_dict() if counter.counting_line else None,
    }
    counter.close()
    print(f"tracking: {n_proc} frames, {track_stats['unique_tracks']} tracks, in={track_stats['in_count']} out={track_stats['out_count']}, fps={track_stats['processing_fps']}")

    all_results[name] = {
        "detection": det_stats,
        "tracking": track_stats,
        "annotation_file": str(ann_path),
        "qc_file": str(qc_path),
        "qc_issue_count": len(qc_report.issues),
        "qc_passed": qc_report.passed,
    }

# Save combined
out_path = OUT / "rf_detr_evaluation.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nSaved {out_path}")
# also save a summary
print(json.dumps({k: {"det_total": v["detection"]["total_detections"], "tracks": v["tracking"]["unique_tracks"], "in": v["tracking"]["in_count"], "out": v["tracking"]["out_count"], "fps": v["tracking"]["processing_fps"]} for k,v in all_results.items()}, indent=2))
