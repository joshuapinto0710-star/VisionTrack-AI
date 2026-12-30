"""Extended (500-frame) stability test on the shortest evaluation video."""

from __future__ import annotations

import json
import time
from pathlib import Path

import psutil

from config.settings import load_settings
from src.analytics.counter import CountingLine
from src.detection.detector import Detector
from src.processing.image_processor import get_detector
from src.processing.video_processor import process_video

PROJECT = Path(__file__).resolve().parent.parent
VIDEO = PROJECT / "data" / "evaluation videos" / "2024-09-09 15-17-01.mp4"
OUT = PROJECT / "evaluation" / "real_world_production" / "accuracy_validation" / "performance"


def main() -> None:
    settings = load_settings()
    detector = get_detector(settings)
    proc = psutil.Process()
    OUT.mkdir(parents=True, exist_ok=True)
    mem_before = proc.memory_info().rss
    t0 = time.time()
    peak = mem_before
    r = process_video(
        str(VIDEO),
        settings=settings,
        detector=detector,
        tracking=True,
        analytics=True,
        counting=True,
        counting_line=CountingLine(start=(0, 360), end=(1280, 360)),
        max_frames=500,
        output_filename="extended_500_frames_annotated.mp4",
    )
    peak = max(peak, proc.memory_info().rss)
    elapsed = time.time() - t0
    report = {
        "video": VIDEO.name,
        "video_sha256": None,
        "frames_requested": 500,
        "frames_processed": r.frames_processed,
        "total_detections": r.total_detections,
        "empty_detection_frames": r.empty_detection_frames,
        "unique_tracks": r.unique_tracks,
        "max_active_tracks": r.max_active_tracks,
        "average_active_tracks": r.average_active_tracks,
        "total_crossings": r.total_crossings,
        "in_count": r.in_count,
        "out_count": r.out_count,
        "directional_counts": r.directional_counts,
        "per_line_counts": r.per_line_counts,
        "crossing_events": r.crossing_events,
        "average_inference_ms": r.average_inference_ms,
        "processing_seconds": r.processing_seconds,
        "processing_fps": r.processing_fps,
        "peak_rss_mb": round(peak / (1024 * 1024), 1),
        "rss_before_mb": round(mem_before / (1024 * 1024), 1),
        "rss_after_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "wall_clock_seconds": round(elapsed, 2),
        "tracking_diagnostics": r.tracking_diagnostics,
        "interrupted": r.interrupted,
        "status": "ok",
    }
    # sha256
    import hashlib

    h = hashlib.sha256()
    with VIDEO.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    report["video_sha256"] = h.hexdigest()
    (OUT / "extended_500_frame_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("frames_processed", "total_detections", "unique_tracks", "total_crossings", "processing_fps", "peak_rss_mb", "rss_after_mb")}, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
