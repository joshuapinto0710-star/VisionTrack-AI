"""Compare tracker settings on identical continuous frame sequences.

Runs in one environment. For each configuration it tracks the same source
frames, then records detections, created/activated/lost/removed tracks and
track lifetime buckets (a short / fragmentation proxy). No accuracy claim is
made: there are no identity labels.

Usage (PowerShell):
    .venv\\Scripts\\python.exe scripts/tracking_config_benchmark.py --out rf_configs.json
    $env:VT_DETECTOR_BACKEND = "rtdetr"
    .venv-rtdetr\\Scripts\\python.exe scripts/tracking_config_benchmark.py --out rt_configs.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import TrackingSettings, load_settings  # noqa: E402
from src.processing.image_processor import get_detector  # noqa: E402
from src.processing.video_processor import process_video  # noqa: E402

ROAD = ("person", "car", "truck", "bus", "motorcycle", "bicycle")

CONFIGS = {
    "high50_new50": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "new_track_thresh": 0.50},
    "high50_new35": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "new_track_thresh": 0.35},
    "high50_new30": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "new_track_thresh": 0.30},
    "high50_new25": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "new_track_thresh": 0.25},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--out", required=True)
    parser.add_argument("--videos", default="all")
    parser.add_argument("--configs", default=",".join(CONFIGS))
    args = parser.parse_args()

    base = load_settings()
    backend = base.detector_backend
    clips = {
        "2024-04-21 10-25-27.mp4": "april21",
        "2024-04-23 10-31-54.mp4": "april23",
        "2024-04-24 10-35-00.mp4": "april24",
        "2024-04-26 10-38-50.mp4": "april26",
    }
    if args.videos != "all":
        keep = set(args.videos.split(","))
        clips = {name: key for name, key in clips.items() if key in keep}
    names = [name.strip() for name in args.configs.split(",") if name.strip()]

    results: list[dict] = []
    for config_name in names:
        config = CONFIGS[config_name]
        tracking = TrackingSettings(
            track_high_thresh=config["track_high_thresh"],
            track_low_thresh=config["track_low_thresh"],
            new_track_thresh=config["new_track_thresh"],
            track_buffer=base.tracking.track_buffer,
            match_thresh=base.tracking.match_thresh,
            frame_rate=base.tracking.frame_rate,
        )
        settings = replace(
            base,
            target_classes=ROAD,
            confidence_threshold=0.25,
            rtdetr_confidence_threshold=0.25,
            tracking=tracking,
        )
        detector = get_detector(settings)
        load_started = time.perf_counter()
        detector.load()
        load_ms = round((time.perf_counter() - load_started) * 1000.0, 1)
        print(f"[config] {config_name} loaded in {load_ms} ms", flush=True)
        per_video: dict[str, dict] = {}
        for index, (video_name, key) in enumerate(clips.items()):
            video = PROJECT_ROOT / "data" / "samples" / video_name
            output_name = f"_cfg_{backend}_{config_name}_{index}.mp4"
            started = time.perf_counter()
            result = process_video(
                video,
                settings,
                detector=detector,
                tracking=True,
                start_frame=args.start,
                max_frames=args.frames,
                output_filename=output_name,
            )
            diagnostics = dict(result.tracking_diagnostics)
            diagnostics.update(
                {
                    "frames_processed": result.frames_processed,
                    "total_detections": result.total_detections,
                    "unique_tracks": result.unique_tracks,
                    "max_active_tracks": result.max_active_tracks,
                    "average_active_tracks": result.average_active_tracks,
                    "processing_fps": round(result.processing_fps, 3),
                    "wall_seconds": round(time.perf_counter() - started, 1),
                }
            )
            per_video[key] = diagnostics
            print(
                f"[{config_name}] {key}: tracks={diagnostics.get('tracks_confirmed', 0)} "
                f"short2-4={diagnostics.get('tracks_hits_2_4', 0)} "
                f"mid5-29={diagnostics.get('tracks_hits_5_29', 0)} "
                f"long30+={diagnostics.get('tracks_hits_30_plus', 0)} "
                f"created={diagnostics.get('tracks_created', 0)} "
                f"refound={diagnostics.get('tracks_refound', 0)}",
                flush=True,
            )
            for path in (
                result.output_path,
                getattr(result, "browser_video_path", None),
                getattr(result, "h264_video_path", None),
            ):
                if path is not None:
                    with contextlib.suppress(OSError):
                        Path(path).unlink(missing_ok=True)
        results.append(
            {
                "config": config_name,
                "thresholds": {
                    **config,
                    "track_buffer": tracking.track_buffer,
                },
                "model_load_ms": load_ms,
                "per_video": per_video,
            }
        )

    payload = {
        "backend": backend,
        "video_interval": {"start_frame": args.start, "frame_count": args.frames},
        "confidence_threshold": 0.25,
        "target_classes": list(ROAD),
        "note": (
            "Tracks are confirmed after two matched frames. Short tracks (hits 2-4) are a "
            "fragmentation/noise proxy; no identity ground truth exists."
        ),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())