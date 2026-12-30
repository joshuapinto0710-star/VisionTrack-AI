# Model Registry

VisionTrack AI uses only open-source models with verified licenses. All
inference runs locally after installation. No cloud API or paid service is
used at runtime.

## RF-DETR Nano (default)

| Field | Value |
| --- | --- |
| Name | RF-DETR Nano |
| Version | rfdetr >= 1.14 |
| Architecture | RF-DETR (transformer-based real-time detector) |
| Task | Object detection (COCO 80 classes; optional `VT_TARGET_CLASSES` filter, dashboard defaults to the 6 road-user classes) |
| Official repository | https://github.com/roboflow/rf-detr |
| Checkpoint source | Roboflow RF-DETR model repository |
| Source-code license | Apache-2.0 |
| Checkpoint license | Apache-2.0 |
| SHA-256 | Verified by the rfdetr package (MD5) |
| Required dependencies | torch, torchvision, rfdetr, scipy, opencv-python, numpy |
| Expected hardware | CPU (GPU optional) |
| Measured performance | ~440 ms/frame average on CPU at 1280x720 (2026-12-30 benchmark, 100 frames) |
| Known limitations | Slower than YOLOv8n on CPU. CPU-only by default. |
| Configuration | VT_MODEL_NAME=rf-detr-nano.pth, VT_DEVICE=cpu, VT_TARGET_CLASSES (optional) |
| Setup | Run `python scripts/download_model.py`; the file is placed at models/rf-detr-nano.pth (about 349 MB, MD5 checked by rfdetr). |

## RT-DETRv2 R18VD (optional)

| Field | Value |
| --- | --- |
| Name | RT-DETRv2 ResNet-18 |
| Version | transformers 4.57.6 |
| Architecture | RT-DETRv2 (transformer-based real-time detector) |
| Task | Object detection (COCO classes; allowed classes are `rtdetr_allowed_classes` = person, car by default, or the shared `VT_TARGET_CLASSES` filter) |
| Official repository | https://github.com/lyuwenyu/RT-DETR |
| Checkpoint source | evaluation/.../experiment_06_rtdetrv2/model/ |
| Source-code license | Apache-2.0 |
| Checkpoint license | Apache-2.0 |
| SHA-256 | d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115 |
| Required dependencies | torch, transformers, opencv-python, pillow, numpy (torchvision is not required) |
| Expected hardware | CPU |
| Measured performance | ~1012 ms/frame average on CPU at 1280x720 (2026-12-30 benchmark, 100 frames; ~1.7-2.3x slower than RF-DETR Nano) |
| Known limitations | Optional backend. Needs separate venv (.venv-rtdetr). |
| Configuration | VT_DETECTOR_BACKEND=rtdetr, VT_TARGET_CLASSES (optional) |
| Setup | Place the model folder (config.json, preprocessor_config.json, model.safetensors) at `evaluation/real_world_annotation/results/experiment_06_rtdetrv2/model/` or set `VT_RTDETR_MODEL_DIR`. The SHA-256 of model.safetensors must match the value above. There is no automatic download script because redistribution of the checkpoint was not verified in this project. |

## Tracker

| Field | Value |
| --- | --- |
| Name | Standalone ByteTrack-style tracker |
| Version | Clean-room implementation |
| Architecture | Kalman filter + IoU association (two-stage) |
| Task | Multi-object tracking |
| License | MIT (clean-room, no code copied) |
| Required dependencies | numpy, scipy |
| Default start threshold | `new_track_thresh=0.35` (presets: accuracy 0.30, balanced 0.35, speed 0.45). An unused detection at or above it starts a tentative track, confirmed by the next matched detection. |
| Diagnostics | `ByteTrackTracker.diagnostics()` / `Tracker.diagnostics()` report detection bands, tentative and duplicate removals, lost/refound tracks and track-length buckets. |
| Known limitations | No appearance re-identification. Identity loss on long occlusion. |

## Model selection rationale

- RF-DETR Nano is the default: Apache-2.0, runs on CPU, end-to-end detector.
- RT-DETRv2 is optional: Apache-2.0, slower but provides a second opinion for
  cross-model agreement checks.
- No proprietary or paid models are used.
- All weights are downloaded explicitly by the user (no auto-download).
