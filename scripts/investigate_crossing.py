"""Investigate the April 26 line-crossing event with the improved event log.

Processes the first 520 frames of the April 26 recording with RF-DETR Nano,
ByteTrack and a mid-height horizontal counting line. Writes the crossing event,
the track trajectory around the event, and nearby detections as evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_settings  # noqa: E402
from src.analytics.counter import CountingLine  # noqa: E402
from src.processing.video_processor import process_video  # noqa: E402

VIDEO = "data/samples/2024-04-26 10-38-50.mp4"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frames", type=int, default=520)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--target-classes",
        default="person,car,truck,bus,motorcycle,bicycle",
        help="Comma-separated classes to keep, or 'all' for every detector class.",
    )
    args = parser.parse_args()

    settings = load_settings()
    if args.target_classes.strip().lower() == "all":
        settings = replace(settings, target_classes=())
    else:
        classes = tuple(name.strip() for name in args.target_classes.split(",") if name.strip())
        settings = replace(settings, target_classes=classes)
    capture = cv2.VideoCapture(VIDEO)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    line_y = height // 2
    line = CountingLine((0, line_y), (width, line_y), in_side=1)

    result = process_video(
        VIDEO,
        settings=settings,
        output_filename="_investigate_crossing.mp4",
        tracking=True,
        analytics=True,
        counting_line=line,
        start_frame=args.start_frame,
        max_frames=args.frames,
        progress_callback=lambda done, total: (
            print(f"[crossing] {done}/{total}", flush=True) if done % 50 == 0 else None
        ),
    )

    events = result.crossing_events
    evidence = []
    for event in events:
        track_id = event["track_id"]
        trajectory = result.trajectories.get(track_id, [])
        event_frame = int(event["source_frame"])
        # object_counter stores only a bounded trajectory ending at the event
        # frame, so infer the source frame of each stored point from the end.
        window = [
            {
                "source_frame": event_frame - (len(trajectory) - 1 - i),
                "center": list(point),
            }
            for i, point in enumerate(trajectory)
        ]
        nearby = [point for point in window if abs(int(point["source_frame"]) - event_frame) <= 20]
        evidence.append(
            {
                "event": event,
                "line_y": line_y,
                "track_trajectory_window": nearby,
                "full_trajectory_length": len(trajectory),
                "distance_from_line_from_px": round(event["from"][1] - line_y, 2),
                "distance_from_line_to_px": round(event["to"][1] - line_y, 2),
            }
        )

    payload = {
        "video": VIDEO,
        "start_frame": result.started_from_frame,
        "frames_processed": result.frames_processed,
        "fps": result.fps,
        "line": line.to_dict(),
        "total_crossings": result.total_crossings,
        "in_count": result.in_count,
        "out_count": result.out_count,
        "events": evidence,
        "processing_fps": round(result.processing_fps, 3),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
