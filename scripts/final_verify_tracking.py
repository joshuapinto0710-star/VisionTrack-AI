"""Continuous tracking verification across the four recordings.

Runs consecutive-frame tracking segments and records track continuity metrics.
ID switches cannot be measured without ground truth; reported as not validated.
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

SEGMENT_FRAMES = 600  # consecutive frames per segment
settings = load_settings()
detector = Detector(settings)

results = {}
for name in VIDEOS:
    print(f"\n=== {name} ===", flush=True)
    path = SAMPLES / name
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(SEGMENT_FRAMES, total)

    tracker = Tracker(settings, frame_rate=round(fps))
    counter = ObjectCounter(counting_line=CountingLine((0, h // 2), (w, h // 2)), trajectory_limit=30)

    track_ids_seen = set()
    per_frame_tracks = []
    det_total = 0
    t0 = time.perf_counter()
    frames_done = 0
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        result = detector.detect(frame)
        tracks = tracker.update(result.detections)
        counter.process(tracks)
        for t in tracks:
            track_ids_seen.add(t.track_id)
        det_total += result.total_detections
        per_frame_tracks.append(len(tracks))
        frames_done += 1
    elapsed = time.perf_counter() - t0
    cap.release()

    # trajectory lengths
    traj_lengths = [len(t.boxes) for t in tracker.tracks]
    # track fragmentation: tracks with very short length
    short_tracks = sum(1 for L in traj_lengths if L < 5)
    # stale removal: tracks whose last update frame < current frame (lost)
    # We approximate by counting tracks not present in last frame
    last_frame_ids = set(t.track_id for t in tracker.tracks if t.age == frames_done)

    results[name] = {
        "video": name,
        "model": "rf-detr-nano",
        "tracker": "standalone ByteTrack",
        "source_interval": {"start_frame": 0, "end_frame_exclusive": frames_done, "frame_count": frames_done},
        "fps": fps,
        "width": w,
        "height": h,
        "total_video_frames": total,
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(frames_done / elapsed, 3) if elapsed > 0 else 0.0,
        "total_detections": det_total,
        "avg_detections_per_frame": round(det_total / frames_done, 3) if frames_done else 0.0,
        "unique_tracks": len(track_ids_seen),
        "tracks_active_at_end": len(last_frame_ids),
        "track_trajectory_length_min": min(traj_lengths) if traj_lengths else 0,
        "track_trajectory_length_max": max(traj_lengths) if traj_lengths else 0,
        "track_trajectory_length_mean": round(sum(traj_lengths) / len(traj_lengths), 2) if traj_lengths else 0.0,
        "track_trajectory_length_median": (sorted(traj_lengths)[len(traj_lengths)//2] if traj_lengths else 0),
        "short_tracks_under_5_frames": short_tracks,
        "avg_tracks_per_frame": round(sum(per_frame_tracks) / len(per_frame_tracks), 3) if per_frame_tracks else 0.0,
        "min_tracks_in_a_frame": min(per_frame_tracks) if per_frame_tracks else 0,
        "max_tracks_in_a_frame": max(per_frame_tracks) if per_frame_tracks else 0,
        "in_count": counter.in_count,
        "out_count": counter.out_count,
        "total_crossings": counter.total_crossings,
        "id_switches": "NOT VALIDATED (no ground truth)",
        "track_fragmentation_assessment": (
            "short_tracks_under_5_frames counts tracks lasting fewer than 5 frames; "
            "may indicate fragmentation or brief appearances"
        ),
        "notes": [
            "Consecutive frames, single segment from frame 0.",
            "ID switches cannot be measured without labelled ground truth.",
            "Occlusion handling and stale-track removal exercised by tracker internals.",
        ],
    }
    tracker.close()
    counter.close()
    print(f"  frames={frames_done} dets={det_total} tracks={len(track_ids_seen)} fps={results[name]['processing_fps']}", flush=True)

payload = {
    "metric_definitions": {
        "unique_tracks": "Number of distinct track IDs created by the tracker over the segment (NOT unique physical objects).",
        "id_switches": "Not validated: no ground-truth track IDs available.",
    },
    "segments": results,
}
(OUT / "continuous_tracking_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print("\nWROTE continuous_tracking_results.json")
