"""Reproducible CPU benchmark for one detector backend.

Runs in the active Python environment. Use ``VT_DETECTOR_BACKEND`` or the
``--backend`` flag to select RF-DETR Nano or RT-DETRv2. Results are written as
JSON so the two environments can be compared on the same source frames.

Usage (PowerShell):
    .venv\\Scripts\\python.exe scripts/ultimate_benchmark.py --mode detection --out eval/.../rf_detection.json
    $env:VT_DETECTOR_BACKEND = "rtdetr"
    .venv-rtdetr\\Scripts\\python.exe scripts/ultimate_benchmark.py --mode detection --out eval/.../rt_detection.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil  # noqa: E402

from config.settings import load_settings  # noqa: E402
from src.analytics.counter import CountingLine  # noqa: E402
from src.processing.video_processor import process_video  # noqa: E402

SAMPLE_VIDEOS = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]
ROAD_CLASSES = ("person", "car", "truck", "bus", "motorcycle", "bicycle")


def _build_settings(args: argparse.Namespace) -> Any:
    settings = load_settings()
    backend = args.backend or settings.detector_backend
    target = tuple(
        c.strip().lower() for c in (args.classes or "").split(",") if c.strip()
    )
    settings = replace(
        settings,
        detector_backend=backend,
        confidence_threshold=args.confidence,
        rtdetr_confidence_threshold=args.confidence,
        target_classes=target,
    )
    settings.validate()
    return settings


def _make_detector(settings: Any) -> Any:
    if settings.detector_backend == "rtdetr":
        from src.detection.rtdetr_detector import RTDetrDetector

        return RTDetrDetector(settings)
    from src.detection.detector import Detector

    return Detector(settings)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def _detection_benchmark(settings: Any, args: argparse.Namespace) -> dict[str, Any]:
    detector = _make_detector(settings)
    process = psutil.Process()
    load_start = time.perf_counter()
    detector.load()
    model_load_ms = round((time.perf_counter() - load_start) * 1000.0, 2)
    peak_rss = process.memory_info().rss / (1024 * 1024)

    per_video: dict[str, Any] = {}
    all_latencies: list[float] = []
    all_confidences: list[float] = []
    class_totals: dict[str, int] = {}
    total_frames = 0
    total_detections = 0
    empty_frames = 0
    cpu_samples: list[float] = []

    for name in SAMPLE_VIDEOS:
        path = Path("data/samples") / name
        capture = cv2.VideoCapture(str(path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        sample_count = min(args.frames, max(frame_count, 1))
        indices = (
            [int(i * (frame_count - 1) / max(sample_count - 1, 1)) for i in range(sample_count)]
            if frame_count > 0
            else []
        )
        latencies: list[float] = []
        frames_done = 0
        video_detections = 0
        video_empty = 0
        video_classes: dict[str, int] = {}
        video_confidences: list[float] = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            process.cpu_percent(interval=None)
            start = time.perf_counter()
            result = detector.detect(frame)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            cpu_samples.append(process.cpu_percent(interval=None))
            latencies.append(elapsed_ms)
            frames_done += 1
            video_detections += result.total_detections
            if result.total_detections == 0:
                video_empty += 1
            for detection in result.detections:
                video_classes[detection.label] = video_classes.get(detection.label, 0) + 1
                video_confidences.append(float(detection.confidence))
            rss = process.memory_info().rss / (1024 * 1024)
            if rss > peak_rss:
                peak_rss = rss
        capture.release()
        per_video[name] = {
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "sampled_frames": frames_done,
            "sample_indices": indices[:frames_done],
            "total_detections": video_detections,
            "empty_frames": video_empty,
            "classes": video_classes,
            "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        }
        all_latencies.extend(latencies)
        all_confidences.extend(video_confidences)
        total_frames += frames_done
        total_detections += video_detections
        empty_frames += video_empty
        for label, count in video_classes.items():
            class_totals[label] = class_totals.get(label, 0) + count
        print(f"[detect] {name}: {frames_done} frames, {video_detections} detections")

    total_seconds = sum(all_latencies) / 1000.0
    return {
        "mode": "detection",
        "backend": settings.detector_backend,
        "model": (
            "rtdetr-v2-r18vd"
            if settings.detector_backend == "rtdetr"
            else settings.model_path.name
        ),
        "confidence_threshold": args.confidence,
        "target_classes": list(settings.target_classes),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "model_load_ms": model_load_ms,
        "peak_rss_mb": round(peak_rss, 1),
        "avg_cpu_percent": round(statistics.mean(cpu_samples), 1) if cpu_samples else 0.0,
        "total_frames": total_frames,
        "total_detections": total_detections,
        "empty_frames": empty_frames,
        "class_totals": class_totals,
        "confidence_mean": round(statistics.mean(all_confidences), 4)
        if all_confidences
        else None,
        "confidence_median": round(statistics.median(all_confidences), 4)
        if all_confidences
        else None,
        "confidence_p95": round(_percentile(all_confidences, 0.95), 4)
        if all_confidences
        else None,
        "latency_ms": {
            "avg": round(statistics.mean(all_latencies), 2) if all_latencies else 0.0,
            "median": round(statistics.median(all_latencies), 2) if all_latencies else 0.0,
            "p95": round(_percentile(all_latencies, 0.95), 2),
            "min": round(min(all_latencies), 2) if all_latencies else 0.0,
            "max": round(max(all_latencies), 2) if all_latencies else 0.0,
        },
        "effective_fps": round(total_frames / total_seconds, 3) if total_seconds else 0.0,
        "per_video": per_video,
    }


def _tracking_benchmark(settings: Any, args: argparse.Namespace) -> dict[str, Any]:
    detector = _make_detector(settings)
    process = psutil.Process()
    peak_rss = process.memory_info().rss / (1024 * 1024)
    per_video: dict[str, Any] = {}
    for video_index, name in enumerate(SAMPLE_VIDEOS):
        path = Path("data/samples") / name
        capture = cv2.VideoCapture(str(path))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        line = CountingLine((0, height // 2), (width, height // 2), in_side=1)
        start = args.start_frame if args.start_frame is not None else 0
        result = process_video(
            str(path),
            settings=settings,
            detector=detector,
            output_filename=f"_bench_{settings.detector_backend}_{video_index}.mp4",
            tracking=True,
            analytics=True,
            counting_line=line,
            start_frame=start,
            max_frames=args.frames,
            progress_callback=lambda done, total, _n=name: (
                print(f"[track] {_n}: {done}/{total}", flush=True) if done % 30 == 0 else None
            ),
        )
        rss = process.memory_info().rss / (1024 * 1024)
        if rss > peak_rss:
            peak_rss = rss
        per_video[name] = {
            "start_frame": result.started_from_frame,
            "frames_processed": result.frames_processed,
            "total_frames_in_source": result.total_frames,
            "fps_source": result.fps,
            "unique_tracks": result.unique_tracks,
            "max_active_tracks": result.max_active_tracks,
            "average_active_tracks": result.average_active_tracks,
            "total_detections": result.total_detections,
            "average_inference_ms": result.average_inference_ms,
            "processing_fps": round(result.processing_fps, 3),
            "unique_counts": result.unique_counts,
            "total_crossings": result.total_crossings,
            "in_count": result.in_count,
            "out_count": result.out_count,
            "per_line_counts": result.per_line_counts,
            "tracking_diagnostics": result.tracking_diagnostics,
            "crossing_events": result.crossing_events,
            "interrupted": result.interrupted,
        }
        for temporary in (
            result.output_path,
            getattr(result, "browser_video_path", None),
            getattr(result, "h264_video_path", None),
        ):
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        print(
            f"[track-summary] {name}: tracks={result.unique_tracks} "
            f"crossings={result.total_crossings}",
            flush=True,
        )
    return {
        "mode": "tracking",
        "backend": settings.detector_backend,
        "confidence_threshold": args.confidence,
        "target_classes": list(settings.target_classes),
        "clip_frames": args.frames,
        "start_frame": args.start_frame,
        "counting_line": "mid-height horizontal, in_side=1 (top to bottom = IN)",
        "tracking_settings": {
            "track_high_thresh": settings.tracking.track_high_thresh,
            "track_low_thresh": settings.tracking.track_low_thresh,
            "new_track_thresh": settings.tracking.new_track_thresh,
            "track_buffer": settings.tracking.track_buffer,
            "match_thresh": settings.tracking.match_thresh,
        },
        "peak_rss_mb": round(peak_rss, 1),
        "per_video": per_video,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VisionTrack AI CPU benchmark")
    parser.add_argument("--mode", choices=["detection", "tracking"], required=True)
    parser.add_argument("--backend", choices=["rf_detr", "rtdetr"], default=None)
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--classes", default=",".join(ROAD_CLASSES))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    settings = _build_settings(args)
    if args.mode == "detection":
        payload = _detection_benchmark(settings, args)
    else:
        payload = _tracking_benchmark(settings, args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("WROTE", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())