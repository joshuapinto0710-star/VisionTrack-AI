"""Generate short review clips from original videos for uncertain cases."""

from __future__ import annotations

from pathlib import Path

import cv2


def generate_review_clip(
    video_path: Path,
    frame_index: int,
    output_path: Path,
    context_frames: int = 15,
    fps_override: float | None = None,
) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, frame_index - context_frames)
    end = min(total, frame_index + context_frames + 1)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        return False
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(start, end):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        # Highlight the target frame.
        if i == frame_index:
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 4)
        writer.write(frame)
    writer.release()
    cap.release()
    return output_path.exists() and output_path.stat().st_size > 0


def generate_clips_for_queue(
    queue_path: Path,
    video_paths: dict[str, Path],
    clips_root: Path,
    context_frames: int = 15,
) -> int:
    import json

    raw = json.loads(queue_path.read_text(encoding="utf-8"))
    cases = raw.get("cases", [])
    updated = False
    count = 0
    for c in cases:
        if c.get("clip_path"):
            continue
        video = c.get("video")
        vp = video_paths.get(video)
        if vp is None or not vp.exists():
            continue
        case_id = c.get("case_id")
        out = clips_root / video / f"{case_id}.mp4"
        fi = int(c.get("frame_index", 0))
        ok = generate_review_clip(vp, fi, out, context_frames=context_frames)
        if ok:
            c["clip_path"] = str(out)
            updated = True
            count += 1
    if updated:
        queue_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return count
