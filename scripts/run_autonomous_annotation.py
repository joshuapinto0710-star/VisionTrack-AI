"""Run autonomous AI annotation + uncertainty detection + review queue."""

from __future__ import annotations

import json
from pathlib import Path

from src.annotation.autonomous import run_autonomous_annotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
VIDEO_DIR = PROJECT_ROOT / "data" / "evaluation videos"

if __name__ == "__main__":
    summary = run_autonomous_annotation(MISSION_DIR, confidence_threshold=0.3)
    print(json.dumps(summary, indent=2))

    # Review clips are generated separately (see scripts/generate_review_clips.py)
    # to keep this step fast.
    print("review queue written")
