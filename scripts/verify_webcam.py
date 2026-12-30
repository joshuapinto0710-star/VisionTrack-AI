"""Exercise the webcam helpers with the real camera and the configured detector.

Usage (PowerShell):
    .venv\\Scripts\\python.exe scripts/verify_webcam.py --out webcam_run.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_settings  # noqa: E402
from src.exceptions import ProcessingError  # noqa: E402
from src.processing.image_processor import get_detector  # noqa: E402
from src.processing.webcam import capture_webcam_frame, open_video_source, read_frame  # noqa: E402
from src.tracking.tracker import Tracker  # noqa: E402

ROAD = ("person", "car", "truck", "bus", "motorcycle", "bicycle")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payload: dict = {"device": args.device, "checks": {}}

    # 1. Single-frame helper: open, read, release.
    started = time.perf_counter()
    frame = capture_webcam_frame(args.device)
    payload["checks"]["capture_webcam_frame"] = {
        "ok": True,
        "shape": list(frame.shape),
        "seconds": round(time.perf_counter() - started, 2),
    }

    # 2. Persistent capture helper: acquire 3 frames, detect and track, then release.
    settings = replace(
        load_settings(),
        target_classes=ROAD,
        confidence_threshold=0.25,
        rtdetr_confidence_threshold=0.25,
    )
    detector = get_detector(settings)
    tracker = Tracker(settings)
    capture = open_video_source(args.device)
    frames = []
    detections = 0
    tracks = 0
    latencies = []
    try:
        for _ in range(3):
            live = read_frame(capture)
            result = detector.detect(live)
            current = tracker.update(result.detections)
            detections += result.total_detections
            tracks = max(tracks, len(current))
            latencies.append(result.inference_ms)
            frames.append(list(live.shape))
    finally:
        capture.release()
    payload["checks"]["open_video_source_detect_track"] = {
        "ok": True,
        "frame_shapes": frames,
        "total_detections": detections,
        "max_active_tracks": tracks,
        "latencies_ms": [round(value, 1) for value in latencies],
        "capture_released": not capture.isOpened(),
        "labels": sorted({d.label for d in result.detections}),
    }

    # 3. Camera unavailable error path with an invalid device index.
    try:
        capture_webcam_frame(97)
    except ProcessingError as exc:
        payload["checks"]["unavailable_camera_error"] = {"raised": True, "message": str(exc)}
    else:
        payload["checks"]["unavailable_camera_error"] = {"raised": False}

    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())