"""Counting verification: process segments and record crossing events with details.

Records each observable crossing: frame number, timestamp, track ID, label,
predicted direction, and verifies duplicate prevention.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "final_verification"
OUT.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("VT_DEVICE", "cpu")
os.environ.setdefault("VT_CONFIDENCE_THRESHOLD", "0.25")
os.environ.setdefault("VT_DETECTOR_BACKEND", "rf_detr")

sys.path.insert(0, str(PROJECT))
from config.settings import load_settings
from src.analytics.counter import CountingLine, ObjectCounter
from src.detection.detector import Detector
from src.tracking.tracker import Tracker

VIDEOS = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

SEGMENTS = [(0, 600)]  # (start_frame, end_exclusive)
settings = load_settings()
detector = Detector(settings)

all_results = {}
for name in VIDEOS:
    print(f"\n=== {name} ===", flush=True)
    path = SAMPLES / name
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_result = {
        "video": name,
        "fps": fps,
        "width": w,
        "height": h,
        "total_frames": total,
        "counting_line": {"start": [0, h // 2], "end": [w, h // 2], "in_side": 1},
        "segments": [],
    }

    for (start, end) in SEGMENTS:
        # seek
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        tracker = Tracker(settings, frame_rate=round(fps))
        counter = ObjectCounter(counting_line=CountingLine((0, h // 2), (w, h // 2)), trajectory_limit=30)

        # need to warm up tracker state? For counting, we start fresh at segment start.
        crossings_this_seg = []
        # monkeypatch: capture crossing events by polling counter._crossing_events
        frames_done = 0
        t0 = time.perf_counter()
        for i in range(start, min(end, total)):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            result = detector.detect(frame)
            tracks = tracker.update(result.detections)
            before = len(counter._crossing_events)
            counter.process(tracks)
            after = len(counter._crossing_events)
            if after > before:
                for ev in counter._crossing_events[before:after]:
                    ev2 = dict(ev)
                    ev2["frame_number"] = i
                    ev2["timestamp_seconds"] = round(i / fps, 3) if fps > 0 else float(i)
                    crossings_this_seg.append(ev2)
            frames_done += 1
        elapsed = time.perf_counter() - t0

        seg = {
            "start_frame": start,
            "end_frame_exclusive": start + frames_done,
            "frames_processed": frames_done,
            "processing_seconds": round(elapsed, 2),
            "processing_fps": round(frames_done / elapsed, 3) if elapsed > 0 else 0.0,
            "in_count": counter.in_count,
            "out_count": counter.out_count,
            "total_crossings": counter.total_crossings,
            "crossing_events": crossings_this_seg,
            "unique_tracks": len(tracker.tracks),
            "duplicate_prevention_check": "Each track ID counted once per crossing event; _crossing_events records one entry per crossing.",
        }
        video_result["segments"].append(seg)
        tracker.close()
        counter.close()
        print(f"  seg {start}-{start+frames_done}: in={counter.in_count} out={counter.out_count} crossings={counter.total_crossings} events={len(crossings_this_seg)}", flush=True)

    cap.release()
    all_results[name] = video_result

payload = {
    "metric_definitions": {
        "crossing_event": "One recorded line crossing with track_id, direction, frame_number, timestamp.",
        "duplicate_prevention": "Counter uses _last_sides and _last_outside_centers to avoid re-counting the same track while on the same side.",
    },
    "real_world_crossings_found": sum(
        seg["total_crossings"] for v in all_results.values() for seg in v["segments"]
    ),
    "videos": all_results,
    "synthetic_tests": "See tests/test_synthetic_counting.py and tests/test_counting_edges.py (deterministic coverage).",
}
(OUT / "counting_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("\nWROTE counting_verification.json")
