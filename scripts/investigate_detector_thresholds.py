"""Controlled detector threshold comparison on identical video frames.

Runs in either environment. Processes the same frames from the April 26
recording at two confidence thresholds and checks that image-file detection
and in-memory frame detection give the same result.

Usage (PowerShell):
    .venv\\Scripts\\python.exe scripts/investigate_detector_thresholds.py --out rf.json
    $env:VT_DETECTOR_BACKEND = "rtdetr"
    .venv-rtdetr\\Scripts\\python.exe scripts/investigate_detector_thresholds.py --out rt.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_settings  # noqa: E402
from src.processing.image_processor import get_detector  # noqa: E402

ROAD = ("person", "car", "truck", "bus", "motorcycle", "bicycle")
VIDEO = PROJECT_ROOT / "data" / "samples" / "2024-04-26 10-38-50.mp4"


def _summarize(result) -> dict:
    return {
        "count": result.total_detections,
        "confidence": sorted((round(d.confidence, 3) for d in result.detections), reverse=True),
        "classes": [
            {"label": d.label, "confidence": round(d.confidence, 3)} for d in result.detections
        ],
        "inference_ms": result.inference_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=130)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base = load_settings()
    backend = base.detector_backend
    settings = replace(
        base,
        target_classes=ROAD,
        confidence_threshold=0.25,
        rtdetr_confidence_threshold=0.25,
    )
    detector = get_detector(settings)

    cap = cv2.VideoCapture(str(VIDEO))
    frames: list[tuple[int, "cv2.Mat"]] = []
    for index in range(args.start, args.start + args.frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append((index, frame))
    cap.release()

    per_frame = []
    for threshold in (0.25, 0.5):
        rows = []
        for index, frame in frames:
            result = detector.detect(frame, confidence=threshold)
            rows.append({"source_frame": index, **_summarize(result)})
        per_frame.append({"threshold": threshold, "frames": rows})

    # Equivalent preprocessing check: file path vs in-memory BGR frame.
    index, sample = frames[0]
    temp_png = Path(tempfile.gettempdir()) / "vt_frame_check.png"
    cv2.imwrite(str(temp_png), sample)
    from_file = detector.detect(temp_png, confidence=0.25)
    from_frame = detector.detect(sample, confidence=0.25)
    same = [
        (round(a.x1, 1), round(a.y1, 1), round(a.confidence, 3), a.label)
        for a in from_file.detections
    ] == [
        (round(b.x1, 1), round(b.y1, 1), round(b.confidence, 3), b.label)
        for b in from_frame.detections
    ]
    temp_png.unlink(missing_ok=True)

    payload = {
        "backend": backend,
        "model": from_frame.model_name,
        "video": VIDEO.name,
        "start_frame": args.start,
        "frame_count": len(frames),
        "target_classes": list(ROAD),
        "per_threshold": per_frame,
        "image_vs_frame_equivalent": same,
        "image_file_detections": from_file.total_detections,
        "frame_detections": from_frame.total_detections,
        "sample_frame": index,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", args.out)
    print(
        "backend",
        backend,
        "frames",
        len(frames),
        "image==frame",
        same,
        "count@0.25",
        sum(row["count"] for row in per_frame[0]["frames"]),
        "count@0.5",
        sum(row["count"] for row in per_frame[1]["frames"]),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())