"""Sample representative frames from the four evaluation videos and generate
AI pseudo-label suggestions.

This script does NOT create ground truth. It extracts frames, runs the
default RF-DETR Nano detector, and writes AI pseudo-label files plus empty
ground-truth templates for human review. Every file records provenance so
AI suggestions can never be mistaken for verified annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2

from config.settings import load_settings
from src.annotation.generator import generate_annotations_from_frames
from src.detection.detector import Detector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "evaluation videos"
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
ANNOTATION_DIR = MISSION_DIR / "annotation"
FRAMES_DIR = ANNOTATION_DIR / "frames"
AI_DIR = ANNOTATION_DIR / "ai_pseudo_labels"
GT_DIR = ANNOTATION_DIR / "ground_truth_templates"
MANIFEST_DIR = ANNOTATION_DIR


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_video_meta(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"width": width, "height": height, "fps": fps, "total_frames": total}


def sample_frame_indices(total: int, count: int, seed: int) -> list[int]:
    """Reproducible stratified sampling: entries, middle, exits, random."""
    if total <= 0:
        return []
    rng = random.Random(seed)
    indices: set[int] = set()
    # Entry frames.
    for i in range(min(count // 4, total)):
        indices.add(min(i * max(1, total // (count * 4)), total - 1))
    # Middle block.
    mid_start = total // 3
    for i in range(min(count // 4, total)):
        idx = mid_start + i * max(1, (total // 3) // max(1, count // 4))
        indices.add(min(idx, total - 1))
    # Exit frames.
    tail_start = max(0, total - total // 10)
    for i in range(min(count // 4, total)):
        idx = tail_start + i * max(1, (total // 10) // max(1, count // 4))
        indices.add(min(idx, total - 1))
    # Random fill.
    pool = list(range(total))
    rng.shuffle(pool)
    for idx in pool:
        if len(indices) >= count:
            break
        indices.add(idx)
    return sorted(indices)[:count]


def extract_frames(path: Path, indices: list[int]) -> tuple[list, list[int], dict]:
    meta = read_video_meta(path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    kept_indices = []
    for target in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames.append(frame)
        kept_indices.append(target)
    cap.release()
    return frames, kept_indices, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-per-video", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = load_settings()
    detector = Detector(settings)
    detector.load()

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    AI_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No videos found in {VIDEO_DIR}")

    manifest_rows = []
    for video in videos:
        meta = read_video_meta(video)
        indices = sample_frame_indices(meta["total_frames"], args.frames_per_video, args.seed)
        frames, kept_indices, _ = extract_frames(video, indices)
        stem = video.stem
        frame_dir = FRAMES_DIR / stem
        frame_dir.mkdir(parents=True, exist_ok=True)

        # Save frame images.
        frame_paths = []
        for idx, frame in zip(kept_indices, frames, strict=True):
            out_path = frame_dir / f"frame_{idx:06d}.png"
            cv2.imwrite(str(out_path), frame)
            frame_paths.append(out_path)

        # AI pseudo-labels.
        frame_dicts, total_ann = generate_annotations_from_frames(
            frames,
            detector,
            fps=meta["fps"],
        )
        # Fix frame_index to actual source frame numbers.
        for source_idx, frame_dict in zip(kept_indices, frame_dicts, strict=True):
            frame_dict["frame_index"] = source_idx
            frame_dict["timestamp"] = round(source_idx / meta["fps"], 6) if meta["fps"] > 0 else float(source_idx)
            for ann in frame_dict.get("annotations", []):
                ann["frame_index"] = source_idx

        ai_payload = {
            "schema_version": "1.0",
            "video": video.name,
            "video_sha256": sha256_file(video),
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "total_frames_in_video": meta["total_frames"],
            "sampled_frame_indices": kept_indices,
            "sampling_strategy": "stratified_entry_middle_exit_plus_random_seed_42",
            "frames": frame_dicts,
            "metadata": {
                "annotation_source": "ai_pseudo_label",
                "model_name": settings.model_path.name,
                "model_version": settings.model_path.name,
                "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
                "warning": "AI-generated pseudo-labels. Not human-verified ground truth.",
                "frames_sampled": len(kept_indices),
                "total_annotations": total_ann,
            },
        }
        ai_path = AI_DIR / f"{stem}_ai_pseudo_labels.json"
        ai_path.write_text(json.dumps(ai_payload, indent=2), encoding="utf-8")

        # Ground-truth template (empty annotations) for human review.
        gt_frames = []
        for source_idx in kept_indices:
            gt_frames.append(
                {
                    "frame_index": source_idx,
                    "timestamp": round(source_idx / meta["fps"], 6) if meta["fps"] > 0 else float(source_idx),
                    "annotations": [],
                }
            )
        gt_payload = {
            "schema_version": "1.0",
            "video": video.name,
            "video_sha256": sha256_file(video),
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "frames": gt_frames,
            "metadata": {
                "annotation_source": "human_ground_truth_template",
                "status": "unannotated",
                "reviewer": None,
                "reviewed_at": None,
                "warning": "Empty template. Fill annotations manually; do not copy AI pseudo-labels without review.",
            },
        }
        gt_path = GT_DIR / f"{stem}_ground_truth_template.json"
        gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")

        manifest_rows.append(
            {
                "video": video.name,
                "video_sha256": sha256_file(video),
                "total_frames": meta["total_frames"],
                "fps": meta["fps"],
                "frames_sampled": len(kept_indices),
                "frames_dir": str(frame_dir.relative_to(PROJECT_ROOT)),
                "ai_pseudo_labels": str(ai_path.relative_to(PROJECT_ROOT)),
                "ground_truth_template": str(gt_path.relative_to(PROJECT_ROOT)),
            }
        )
        print(f"{video.name}: sampled {len(kept_indices)} frames, {total_ann} AI annotations")

    manifest_json = MANIFEST_DIR / "sampling_manifest.json"
    manifest_json.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    manifest_csv = MANIFEST_DIR / "sampling_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Manifest written: {manifest_json}")


if __name__ == "__main__":
    main()
