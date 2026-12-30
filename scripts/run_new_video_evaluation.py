"""Batch evaluation of the four newly downloaded recordings.

Processes a bounded sample (MAX_FRAMES) of each video with the default
RF-DETR Nano detector in tracking + analytics mode, with a horizontal
mid-height counting line. Writes per-video JSON reports and an aggregate
summary under evaluation/real_world_production/.
"""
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
VIDEOS = [
    "2024-04-30 15-59-50.mp4",
    "2024-04-30 17-17-27.mp4",
    "2024-05-07 18-24-33.mp4",
    "2024-09-09 15-17-01.mp4",
]
SRC_DIR = PROJECT / "data" / "evaluation videos"
OUT_ROOT = PROJECT / "evaluation" / "real_world_production"
MAX_FRAMES = 150


def safe_stem(name: str) -> str:
    return name.replace(" ", "_").replace("-", "_")


def main() -> None:
    settings = load_settings()
    detector = get_detector(settings)
    proc = psutil.Process()
    results = []
    for name in VIDEOS:
        path = SRC_DIR / name
        stem = Path(name).stem
        out_name = f"neweval_{safe_stem(stem)}_annotated.mp4"
        print(f"\n===== {name} (max {MAX_FRAMES} frames) =====", flush=True)
        mem_before = proc.memory_info().rss
        t0 = time.time()
        peak = mem_before
        try:
            r = process_video(
                str(path),
                settings=settings,
                detector=detector,
                tracking=True,
                analytics=True,
                counting=True,
                counting_line=CountingLine(start=(0, 360), end=(1280, 360)),
                max_frames=MAX_FRAMES,
                output_filename=out_name,
            )
            # sample peak during run not captured; record end peak
            peak = max(peak, proc.memory_info().rss)
            elapsed = time.time() - t0
            report = {
                "video": name,
                "sha256": None,
                "resolution": f"{r.width}x{r.height}",
                "fps_source": r.fps,
                "total_frames_in_file": r.total_frames,
                "duration_seconds": r.duration_seconds,
                "frames_processed": r.frames_processed,
                "frames_sampled": MAX_FRAMES,
                "sample_start_frame": 0,
                "total_detections": r.total_detections,
                "empty_detection_frames": r.empty_detection_frames,
                "average_inference_ms": r.average_inference_ms,
                "processing_seconds": r.processing_seconds,
                "processing_fps": r.processing_fps,
                "unique_tracks": r.unique_tracks,
                "max_active_tracks": r.max_active_tracks,
                "average_active_tracks": r.average_active_tracks,
                "total_crossings": r.total_crossings,
                "in_count": r.in_count,
                "out_count": r.out_count,
                "unique_counts": r.unique_counts,
                "directional_counts": r.directional_counts,
                "per_line_counts": r.per_line_counts,
                "crossing_events": r.crossing_events,
                "interrupted": r.interrupted,
                "output_video": str(r.output_path),
                "h264_video": str(r.h264_video_path) if r.h264_video_path else None,
                "peak_rss_mb": round(peak / (1024 * 1024), 1),
                "rss_before_mb": round(mem_before / (1024 * 1024), 1),
                "wall_clock_seconds": round(elapsed, 2),
                "detector": "RF-DETR Nano",
                "counting_line": {"start": [0, 360], "end": [1280, 360]},
                "status": "ok",
                "error": None,
            }
            # write per-video json
            det_dir = OUT_ROOT / "detection"
            det_dir.mkdir(parents=True, exist_ok=True)
            json_path = det_dir / f"{safe_stem(stem)}_report.json"
            json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"  frames={r.frames_processed} dets={r.total_detections} tracks={r.unique_tracks} "
                  f"cross={r.total_crossings} (in {r.in_count}/out {r.out_count}) "
                  f"fps={r.processing_fps:.3f} rss_peak={peak/(1024*1024):.0f}MB", flush=True)
            results.append(report)
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"  ERROR: {exc}", flush=True)
            report = {
                "video": name,
                "status": "error",
                "error": str(exc),
                "wall_clock_seconds": round(elapsed, 2),
            }
            det_dir = OUT_ROOT / "detection"
            det_dir.mkdir(parents=True, exist_ok=True)
            (det_dir / f"{safe_stem(stem)}_report.json").write_text(
                json.dumps(report, indent=2, default=str), encoding="utf-8"
            )
            results.append(report)

    # aggregate
    agg_dir = OUT_ROOT / "final_reports"
    agg_dir.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "detector": "RF-DETR Nano",
        "max_frames_per_video": MAX_FRAMES,
        "counting_line": {"start": [0, 360], "end": [1280, 360]},
        "videos": [
            {
                "video": r["video"],
                "status": r.get("status"),
                "frames_processed": r.get("frames_processed"),
                "total_detections": r.get("total_detections"),
                "unique_tracks": r.get("unique_tracks"),
                "total_crossings": r.get("total_crossings"),
                "in_count": r.get("in_count"),
                "out_count": r.get("out_count"),
                "processing_fps": r.get("processing_fps"),
                "average_inference_ms": r.get("average_inference_ms"),
                "peak_rss_mb": r.get("peak_rss_mb"),
            }
            for r in results
        ],
        "totals": {
            "frames_processed": sum(r.get("frames_processed", 0) or 0 for r in results),
            "total_detections": sum(r.get("total_detections", 0) or 0 for r in results),
            "unique_tracks": sum(r.get("unique_tracks", 0) or 0 for r in results),
            "total_crossings": sum(r.get("total_crossings", 0) or 0 for r in results),
            "in_count": sum(r.get("in_count", 0) or 0 for r in results),
            "out_count": sum(r.get("out_count", 0) or 0 for r in results),
        },
    }
    (agg_dir / "new_video_evaluation_summary.json").write_text(
        json.dumps(aggregate, indent=2, default=str), encoding="utf-8"
    )
    print("\n===== AGGREGATE =====")
    print(json.dumps(aggregate["totals"], indent=2))
    print("Wrote", agg_dir / "new_video_evaluation_summary.json")


if __name__ == "__main__":
    main()