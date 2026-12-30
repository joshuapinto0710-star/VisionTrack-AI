"""Sample 25 frames per evaluation video for human-verified ground truth.

This script does NOT overwrite existing AI pseudo-labels or review state. It
creates a separate sampled review dataset under
evaluation/real_world_production/accuracy_validation/annotation/verified_review/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from config.settings import load_settings
from src.annotation.sampling import sample_frame_indices
from src.detection.detector import Detector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "evaluation videos"
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
ANNOTATION_DIR = MISSION_DIR / "annotation"
REVIEW_ROOT = ANNOTATION_DIR / "verified_review"
FRAMES_DIR = REVIEW_ROOT / "frames"
SUGGESTIONS_DIR = REVIEW_ROOT / "ai_suggestions"
STORE_PATH = REVIEW_ROOT / "sampled_review_state.json"
MANIFEST_PATH = REVIEW_ROOT / "sampled_frames_manifest.json"

SEED = 2026
FRAMES_PER_VIDEO = 25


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


def extract_frames(path: Path, indices: list[int]) -> tuple[list, list[int], dict]:
    meta = read_video_meta(path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    kept = []
    for target in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        frames.append(frame)
        kept.append(target)
    cap.release()
    return frames, kept, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-per-video", type=int, default=FRAMES_PER_VIDEO)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    settings = load_settings()
    detector = Detector(settings)
    detector.load()

    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    SUGGESTIONS_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No videos found in {VIDEO_DIR}")

    from src.annotation.verified_review import SampledReviewStore

    store = SampledReviewStore(STORE_PATH)

    manifest_rows = []
    for video in videos:
        meta = read_video_meta(video)
        indices = sample_frame_indices(meta["total_frames"], args.frames_per_video, args.seed)
        frames, kept, _ = extract_frames(video, indices)

        stem = video.stem
        frame_dir = FRAMES_DIR / stem
        frame_dir.mkdir(parents=True, exist_ok=True)

        frame_paths = []
        for idx, frame in zip(kept, frames, strict=True):
            out_path = frame_dir / f"frame_{idx:06d}.png"
            if not out_path.exists():
                cv2.imwrite(str(out_path), frame)
            frame_paths.append(out_path)

        # AI suggestions (RF-DETR) as suggestions only.
        from src.annotation.generator import generate_annotations_from_frames

        frame_dicts, total_ann = generate_annotations_from_frames(
            frames,
            detector,
            fps=meta["fps"],
        )
        for source_idx, frame_dict in zip(kept, frame_dicts, strict=True):
            frame_dict["frame_index"] = source_idx
            frame_dict["timestamp"] = (
                round(source_idx / meta["fps"], 6) if meta["fps"] > 0 else float(source_idx)
            )
            for ann in frame_dict.get("annotations", []):
                ann["frame_index"] = source_idx
                ann["annotation_source"] = "ai_proposal"

        suggestions_payload = {
            "schema_version": "1.0",
            "video": video.name,
            "video_sha256": sha256_file(video),
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "total_frames_in_video": meta["total_frames"],
            "sampled_frame_indices": kept,
            "sampling_seed": args.seed,
            "sampling_method": "stratified_temporal_bins_seed_2026",
            "frames": frame_dicts,
            "metadata": {
                "annotation_source": "ai_proposal",
                "model_name": settings.model_path.name,
                "warning": "AI-generated suggestions. Not human-verified ground truth.",
                "frames_sampled": len(kept),
                "total_annotations": total_ann,
            },
        }
        suggestions_path = SUGGESTIONS_DIR / f"{stem}_ai_suggestions.json"
        suggestions_path.write_text(json.dumps(suggestions_payload, indent=2), encoding="utf-8")

        # Register frames in review store.
        ai_by_frame = {int(f["frame_index"]): f for f in frame_dicts}
        for idx in kept:
            frame_path = frame_dir / f"frame_{idx:06d}.png"
            suggestions = ai_by_frame.get(idx, {}).get("annotations", [])
            store.add_frame(
                video=video.name,
                frame_index=idx,
                frame_path=str(frame_path),
                width=meta["width"],
                height=meta["height"],
                fps=meta["fps"],
                timestamp_seconds=round(idx / meta["fps"], 6) if meta["fps"] > 0 else float(idx),
                ai_suggestions=suggestions,
                metadata={"sampling_seed": args.seed},
            )

        manifest_rows.append(
            {
                "video": video.name,
                "video_sha256": sha256_file(video),
                "total_frames": meta["total_frames"],
                "fps": meta["fps"],
                "frames_sampled": len(kept),
                "sampling_seed": args.seed,
                "sampling_method": "stratified_temporal_bins_seed_2026",
                "frames_dir": str(frame_dir.relative_to(PROJECT_ROOT)),
                "ai_suggestions": str(suggestions_path.relative_to(PROJECT_ROOT)),
            }
        )
        print(f"{video.name}: sampled {len(kept)} frames, {total_ann} AI suggestions")

    MANIFEST_PATH.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    print(f"Manifest written: {MANIFEST_PATH}")
    print(f"Review store: {STORE_PATH}")


if __name__ == "__main__":
    main()
