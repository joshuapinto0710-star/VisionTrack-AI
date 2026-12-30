import json
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("VT_DEVICE", "cpu")
from config.settings import load_settings
from src.analytics.counter import CountingLine, ObjectCounter
from src.annotation.generator import generate_annotations_from_frames
from src.detection.detector import Detector
from src.tracking.tracker import Tracker

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation"
OUT.mkdir(parents=True, exist_ok=True)

settings = load_settings()
detector = Detector(settings)
videos = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

results = {}
for name in videos:
    print(f"\n=== E2E {name} ===", flush=True)
    path = SAMPLES / name
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = Tracker(settings, frame_rate=round(fps))
    counter = ObjectCounter(counting_line=CountingLine((0, h//2), (w, h//2)), trajectory_limit=10)
    n = 0
    frames = []
    t0 = time.perf_counter()
    ok_frames = 0
    det_total = 0
    track_ids_seen = set()
    try:
        while n < 60:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
            r = detector.detect(frame)
            tracks = tracker.update(r.detections)
            counter.process(tracks)
            for t in tracks:
                track_ids_seen.add(t.track_id)
            det_total += r.total_detections
            ok_frames += 1
            n += 1
        elapsed = time.perf_counter() - t0
        # annotation export
        ann_frames, ann_total = generate_annotations_from_frames(frames[:5], detector, fps=fps, model_version="rf-detr-nano")
        ann_path = OUT / f"{Path(name).stem.replace(' ','_')}_e2e_annotations.json"
        import json as _j
        ann_path.write_text(_j.dumps({"frames": ann_frames}, indent=2), encoding="utf-8")
        # counter export
        cpath = OUT / f"{Path(name).stem.replace(' ','_')}_e2e_counter.json"
        counter.export_json(cpath)
        results[name] = {
            "frames_processed": ok_frames,
            "processing_seconds": round(elapsed,2),
            "processing_fps": round(ok_frames/elapsed,2) if elapsed>0 else 0.0,
            "total_detections": det_total,
            "unique_tracks": counter.total_unique,
            "track_ids_generated": len(track_ids_seen),
            "in_count": counter.in_count,
            "out_count": counter.out_count,
            "annotations_written": ann_total,
            "annotation_file_exists": ann_path.exists(),
            "counter_file_exists": cpath.exists(),
            "status": "OK",
        }
        print(f"  frames={ok_frames} dets={det_total} tracks={counter.total_unique} ids={len(track_ids_seen)} in={counter.in_count} out={counter.out_count} fps={results[name]['processing_fps']}", flush=True)
    except Exception as e:
        results[name] = {"status": "ERROR", "error": str(e)}
        print(f"  ERROR: {e}", flush=True)
    finally:
        cap.release()
        tracker.close()
        counter.close()

out_path = OUT / "end_to_end_validation.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nSaved {out_path}")
print(json.dumps(results, indent=2))
