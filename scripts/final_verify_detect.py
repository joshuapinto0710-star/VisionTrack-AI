"""Reproducible, resumable full-duration detection sampling (RF-DETR Nano).

Samples ~1 frame per second from each of the four recordings and records
per-detection rows: video, frame number, timestamp, model, class, confidence,
bounding box, processing latency. Also records per-frame summary.

Resumable: writes per-video JSON; skips videos already done.
"""
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "final_verification"
OUT.mkdir(parents=True, exist_ok=True)
PROGRESS = OUT / "four_video_detection_progress.json"

os.environ.setdefault("VT_DEVICE", "cpu")
os.environ.setdefault("VT_CONFIDENCE_THRESHOLD", "0.25")
os.environ.setdefault("VT_DETECTOR_BACKEND", "rf_detr")

sys.path.insert(0, str(PROJECT))
from config.settings import load_settings
from src.detection.detector import Detector

VIDEOS = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

settings = load_settings()
detector = Detector(settings)

# load progress
progress = {}
if PROGRESS.exists():
    try:
        progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
    except Exception:
        progress = {}

all_results = progress.get("videos", {})

for name in VIDEOS:
    if name in all_results and all_results[name].get("status") == "done":
        print(f"SKIP (already done): {name}", flush=True)
        continue
    path = SAMPLES / name
    print(f"\n=== {name} ===", flush=True)
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps)))  # ~1 frame/sec
    print(f"  fps={fps} size={w}x{h} total={total} step={step}", flush=True)

    detections_list = []
    per_frame = []
    frame_idx = 0
    sampled = 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_idx % step == 0:
            t_start = time.perf_counter()
            result = detector.detect(frame)
            lat_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            ts = round(frame_idx / fps, 3) if fps > 0 else float(frame_idx)
            per_frame.append({
                "frame_number": frame_idx,
                "timestamp_seconds": ts,
                "inference_ms": lat_ms,
                "num_detections": result.total_detections,
            })
            for d in result.detections:
                detections_list.append({
                    "video": name,
                    "frame_number": frame_idx,
                    "timestamp_seconds": ts,
                    "model": "rf-detr-nano",
                    "class": d.label,
                    "confidence": round(float(d.confidence), 4),
                    "bbox_xyxy": [round(d.x1, 2), round(d.y1, 2), round(d.x2, 2), round(d.y2, 2)],
                    "inference_ms": lat_ms,
                })
            sampled += 1
            if sampled % 25 == 0:
                print(f"  sampled={sampled} frame={frame_idx}/{total} dets_so_far={len(detections_list)}", flush=True)
        frame_idx += 1
    cap.release()
    elapsed = time.perf_counter() - t0
    print(f"  done: sampled={sampled} frames, detections={len(detections_list)}, elapsed={elapsed:.1f}s", flush=True)

    # per-frame latency stats
    lats = [pf["inference_ms"] for pf in per_frame]
    import statistics
    lats_sorted = sorted(lats)
    p95 = lats_sorted[int(0.95 * (len(lats_sorted)-1))] if lats_sorted else 0.0
    summary = {
        "video": name,
        "model": "rf-detr-nano",
        "total_frames": total,
        "fps": fps,
        "width": w,
        "height": h,
        "sampling_step_frames": step,
        "frames_sampled": sampled,
        "total_detections": len(detections_list),
        "avg_detections_per_frame": round(len(detections_list) / sampled, 3) if sampled else 0.0,
        "avg_inference_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
        "median_inference_ms": round(statistics.median(lats), 2) if lats else 0.0,
        "p95_inference_ms": round(p95, 2),
        "min_inference_ms": round(min(lats), 2) if lats else 0.0,
        "max_inference_ms": round(max(lats), 2) if lats else 0.0,
        "processing_seconds": round(elapsed, 2),
        "effective_fps": round(sampled / elapsed, 3) if elapsed > 0 else 0.0,
        "status": "done",
    }

    # class counts
    from collections import Counter
    cc = Counter(d["class"] for d in detections_list)
    summary["detections_per_class"] = dict(cc)

    all_results[name] = {
        "summary": summary,
        "per_frame": per_frame,
        "detections": detections_list,
    }
    progress["videos"] = all_results
    PROGRESS.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    print(f"  saved progress", flush=True)

# final consolidated file
final = {
    "metric_definitions": {
        "total_detections": "Total detection rows (one per detected object in a sampled frame). NOT unique objects.",
        "frames_sampled": "Number of frames on which detection was run (~1 per second).",
        "avg_detections_per_frame": "total_detections / frames_sampled.",
        "unique_tracks": "NOT in this file; see continuous_tracking_results.json.",
    },
    "videos": all_results,
}
(OUT / "four_video_detection_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
print("\nWROTE four_video_detection_results.json")
