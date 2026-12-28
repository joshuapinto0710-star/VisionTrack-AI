# Final Project Report - VisionTrack AI

## Project overview

VisionTrack AI is a CPU-focused computer vision application for detection, tracking,
counting, analytics, evaluation and benchmarking. This report reflects the actual
repository state, corrected metrics and measured results.

## Final architecture

- Streamlit dashboard in `app.py`.
- RF-DETR Nano detector in `src/detection/detector.py`.
- Optional RT-DETRv2 detector in `src/detection/rtdetr_detector.py`.
- ByteTrack-style tracker in `src/tracking/`.
- Video processing in `src/processing/video_processor.py`.
- Evaluation and metrics in `src/evaluation/`.
- Ground-truth loading in `src/evaluation/ground_truth.py`.

## Detector comparison

Corrected per-frame evaluation on 30 frames (frames 120-149):

RF-DETR Nano:
- TP: 16
- FP: 155
- FN: 100
- Precision: 0.0936
- Recall: 0.1379
- F1: 0.1115
- Person recall: 0.0411
- Car recall: 0.3023
- Inference: 0.793 s/frame

RT-DETRv2 R18, corrected per-frame (person and car):
- TP: 15
- FP: 125
- FN: 101
- Precision: 0.1071
- Recall: 0.1293
- F1: 0.1172

RT-DETRv2 R18 best threshold grid (person 0.60, car 0.50):
- TP: 15
- FP: 116
- FN: 101
- F1: 0.1215

A historical flattened RT-DETR result showed TP 39. That result is invalid because
predictions were matched across frames instead of per frame. The corrected per-frame
result is TP 15.

## Selected detector and justification

RF-DETR Nano remains the production default. RT-DETRv2 R18 has similar or slightly
better corrected F1, but person recall remains low. RT-DETRv2 is optional and is
not integrated into the application default. No production default change was made.

## Detection evaluation

Corrected evaluation includes:
- Per-frame matching only.
- MOTP using matched IoU values.
- COCO-style AP at IoU 0.50 to 0.95.
- AP@0.50 and AP@0.75.
- Per-class AP.
- Object-size buckets.
- Mostly tracked and mostly lost counts.

## Tracking evaluation

RF-DETR Nano tracker baseline:
- TP: 13
- FP: 191
- FN: 103
- ID switches: 0
- Fragments: 0
- MOTA: -1.5345
- MOTP: 0.6197
- IDF1: 1.0, degenerate because only 3 of 7 ground-truth identities were matched
- Mostly tracked: 0
- Mostly lost: 5
- Unique track IDs: 13

RT-DETRv2 optional tracker baseline:
- TP: 11
- FP: 109
- FN: 105
- MOTA: -0.8448
- MOTP: 0.6064

HOTA was not evaluated because no suitable dependency was available.

## Counting evaluation

Synthetic counting tests passed. No manually verified real-world crossing events
were available. Seven predicted crossings do not establish counting accuracy.
Counting accuracy remains unvalidated.

## Dataset

- Original dataset: 30 frames, 116 annotations, 7 unique identities.
- Expanded dataset: 4 additional frames, 16 annotations, 10 unique identities.
- Total distinct annotated frames: 34.
- Total annotations: 132.
- Classes represented: person and car only.
- The dataset is too small to establish broad generalization.

## Runtime and memory

- RF-DETR Nano: about 0.793 s/frame in Phase 6.
- RT-DETRv2 R18: about 0.911 s/frame.
- RT-DETRv2 peak RSS: 602.1 MB.
- RT-DETRv2 model load: 0.204 s.

## Test results

- Full pytest: 242 passed, 1 skipped.
- Ruff check: passed.
- Ruff format check: passed.
- pip check: passed.

## Licence information

- RF-DETR Nano is Apache-2.0.
- RT-DETRv2 R18 is Apache-2.0.
- RT-DETRv2 checkpoint SHA-256:
  d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115.
- No AGPL dependency was introduced.

## Known limitations

- Ground truth is limited to 34 distinct frames.
- Only person and car are annotated.
- Person detection is weak.
- Tracking identity coverage is limited.
- HOTA is not implemented.
- Counting accuracy is not independently validated.
- RT-DETRv2 is not integrated into the application.
- The dataset is too small to establish broad generalization.

## Future improvements

- Annotate more frames and classes.
- Improve pedestrian detection.
- Implement HOTA.
- Validate counting with manual ground truth.
- Decide on RT-DETRv2 production integration after further validation.

## Release readiness

Partially ready. Automated checks pass, but detection quality, ground-truth
coverage, tracking metric depth, counting validation and RT-DETRv2 integration
remain incomplete.