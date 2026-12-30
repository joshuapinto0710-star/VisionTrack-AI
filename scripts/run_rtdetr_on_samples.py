"""Run the optional RT-DETRv2 detector on the sampled annotation frames.

Writes secondary pseudo-labels and cross-model refinement outputs under
evaluation/real_world_production/accuracy_validation/annotation/.
Must be run with the .venv-rtdetr interpreter.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from config.settings import Settings, load_settings
from src.annotation.refinement import refine_annotations
from src.detection.rtdetr_detector import RTDetrDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MISSION_DIR = PROJECT_ROOT / "evaluation" / "real_world_production" / "accuracy_validation"
ANNOTATION_DIR = MISSION_DIR / "annotation"
FRAMES_DIR = ANNOTATION_DIR / "frames"
AI_DIR = ANNOTATION_DIR / "ai_pseudo_labels"
RT_DIR = ANNOTATION_DIR / "rtdetr_pseudo_labels"
REFINE_DIR = ANNOTATION_DIR / "refined"
MANIFEST_PATH = ANNOTATION_DIR / "sampling_manifest.json"


def main() -> None:
    settings = load_settings()
    # Force RT-DETR backend.
    settings = Settings(
        detector_backend="rtdetr",
        rtdetr_model_dir=settings.rtdetr_model_dir,
        project_root=settings.project_root,
        outputs_dir=settings.outputs_dir,
        data_dir=settings.data_dir,
    )
    detector = RTDetrDetector(settings)
    detector.load()

    RT_DIR.mkdir(parents=True, exist_ok=True)
    REFINE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest:
        video_name = entry["video"]
        stem = Path(video_name).stem
        frame_dir = FRAMES_DIR / stem
        ai_path = AI_DIR / f"{stem}_ai_pseudo_labels.json"
        ai_payload = json.loads(ai_path.read_text(encoding="utf-8"))
        sampled_indices = ai_payload["sampled_frame_indices"]
        meta = {
            "width": ai_payload["width"],
            "height": ai_payload["height"],
            "fps": ai_payload["fps"],
        }

        frame_paths = [frame_dir / f"frame_{idx:06d}.png" for idx in sampled_indices]
        # Read frames.
        frames = []
        for fp in frame_paths:
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Cannot read frame: {fp}")
            frames.append(img)

        # Run RT-DETR per frame.
        rt_frames = []
        total = 0
        for source_idx, frame in zip(sampled_indices, frames, strict=True):
            valid = frame
            result = detector.detect(valid)
            annotations = []
            for det in result.detections:
                annotations.append(
                    {
                        "object_id": -1,
                        "label": str(det.label),
                        "box": [float(det.x1), float(det.y1), float(det.x2), float(det.y2)],
                        "confidence": float(det.confidence),
                        "track_id": None,
                        "visibility": "unknown",
                        "model_name": "rtdetr-v2-r18vd",
                        "model_version": "rtdetr-v2-r18vd",
                        "annotation_source": "ai_pseudo_label",
                    }
                )
                total += 1
            rt_frames.append(
                {
                    "frame_index": source_idx,
                    "timestamp": round(source_idx / meta["fps"], 6) if meta["fps"] > 0 else float(source_idx),
                    "annotations": annotations,
                }
            )

        rt_payload = {
            "schema_version": "1.0",
            "video": video_name,
            "video_sha256": ai_payload["video_sha256"],
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "frames": rt_frames,
            "metadata": {
                "annotation_source": "ai_pseudo_label",
                "model_name": "rtdetr-v2-r18vd",
                "model_version": "rtdetr-v2-r18vd",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "warning": "AI-generated pseudo-labels (RT-DETRv2). Not human-verified ground truth.",
                "frames_sampled": len(sampled_indices),
                "total_annotations": total,
            },
        }
        rt_path = RT_DIR / f"{stem}_rtdetr_pseudo_labels.json"
        rt_path.write_text(json.dumps(rt_payload, indent=2), encoding="utf-8")

        # Refine RF against RT.
        refined = refine_annotations(
            ai_payload["frames"],
            rt_frames,
            primary_model="rf-detr-nano",
            secondary_model="rtdetr-v2-r18vd",
        )
        refined_payload = {
            "schema_version": "1.0",
            "video": video_name,
            "video_sha256": ai_payload["video_sha256"],
            "width": meta["width"],
            "height": meta["height"],
            "fps": meta["fps"],
            "sampled_frame_indices": sampled_indices,
            **refined,
        }
        refine_path = REFINE_DIR / f"{stem}_refined.json"
        refine_path.write_text(json.dumps(refined_payload, indent=2), encoding="utf-8")
        print(f"{video_name}: RT-DETR {total} annotations, refined written")

    print("Done.")


if __name__ == "__main__":
    main()
