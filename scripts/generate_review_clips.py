"""Generate short review clips for unresolved review cases."""

from __future__ import annotations

import json
from pathlib import Path

from src.annotation.review_clips import generate_clips_for_queue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
VIDEO_DIR = PROJECT_ROOT / "data" / "evaluation videos"

if __name__ == "__main__":
    queue_path = MISSION_DIR / "annotation" / "review_state" / "review_queue.json"
    video_paths = {p.name: p for p in VIDEO_DIR.glob("*.mp4")}
    clips_root = MISSION_DIR / "annotation" / "review_clips"
    n = generate_clips_for_queue(queue_path, video_paths, clips_root, context_frames=10)
    print("clips generated:", n)
