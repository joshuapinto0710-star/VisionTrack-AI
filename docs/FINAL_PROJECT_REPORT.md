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

## Phase 15 update (AI-generated, AI-reviewed labels)

The original ground truth for frames 120-149 is invalid template data (Phase 14
audit): its boxes sit on the wrong objects. All older detection and tracking
numbers in this report that use that ground truth are therefore historical and
invalid. They are kept below for record only.

Phase 15 rebuilt the labels for the 30 frames 120-149 from the original video
frames with AI only (one AI reviewer, no human reviewer, no detector used to
place boxes): 156 boxes, 10 persistent tracks. The labels are AI-generated and
AI-reviewed, not human-verified ground truth. Reports:
`evaluation/real_world_annotation/results/phase_15_ai_validation/`.

Evaluation on the Phase 15 labels (per-frame, class-aware, IoU 0.5, no tuning):

RF-DETR Nano (default threshold 0.25, class-aware NMS 0.70, full frame, CPU):
- TP 139, FP 79, FN 17, precision 0.638, recall 0.891, F1 0.743, mean matched IoU 0.794.
- With non-target detections as background false positives: TP 139, FP 158, FN 17, precision 0.468, recall 0.891, F1 0.614.
- Per class (F1): person 0.690, car 0.945, truck 0.667; no bus, motorcycle or bicycle instances.
- Inference: 383.9 ms/frame; process RSS 837.4 MB after model load (peak 837.4 MB).

RT-DETRv2 R18VD (cached predictions, threshold 0.25, full frame, CPU):
- TP 137, FP 320, FN 19, precision 0.300, recall 0.878, F1 0.447, mean matched IoU 0.771.
- With non-target detections as background false positives: TP 137, FP 457, FN 19, precision 0.231, recall 0.878, F1 0.365.
- Inference: 911.5 ms/frame from the cached run. Memory was not measured in Phase 15 because the optional environment has no torch.

Limits: one recording only (30 consecutive frames, 1.2 s); splits are
time-ordered frames of the same clip, so independent recording-level
generalization cannot be measured. No detector default was changed.

## RT-DETRv2 resolution (production phase)

The optional RT-DETRv2 environment (`.venv-rtdetr`) was missing PyTorch. This has been
resolved by installing CPU-only PyTorch 2.16.0+cpu, opencv-python, pillow and pytest.
RT-DETRv2 now loads the checkpoint and runs inference (1548 ms, 6 detections on
frame 120). All 15 RT-DETRv2 tests pass. RF-DETR Nano remains the default.

## Phase 16 update (final completion)

Phase 16 re-ran the full pipeline once and produced final deliverables under
`evaluation/real_world_annotation/results/phase_16_final_completion/` (ignored by
Git). No commit, push or tag was performed.

Code fixes applied in Phase 16 (all tested):
- `src/evaluation/metrics.py`: IDF1 corrected (IDFN/IDFP now include all
  unmatched GT/pred boxes); added `id_true_positives`, `id_false_positives`,
  `id_false_negatives`, `id_precision`, `id_recall`, `mean_matched_iou`;
  Hungarian assignment via scipy with greedy fallback.
- `src/analytics/counter.py`: crossings counted only inside the drawn line
  segment (`_crossing_within_segment`).
- `src/tracking/bytetrack.py`: removed tracks no longer linger in `lost_stracks`
  one frame (`lost = _sub_stracks(lost, removed_now)`).
- `src/tracking/tracker.py`: `frame_rate` parameter added and validated.
- `src/processing/video_processor.py`: writer/result dims from first frame;
  own tracker gets `frame_rate=round(metadata.fps)`.
- `app.py`: `CountingLine` import; dashboard adds "IN direction" selectbox
  (Top to bottom / Bottom to top); stale-state keys for image/video outputs.

Final results (Phase 16):
- Annotation audit: 156 annotations, 0 issues.
- RF-DETR Nano: TP 139, FP 79, FN 17, precision 0.638, recall 0.891, F1 0.743,
  mean matched IoU 0.794. Reproduced Phase 15 cache (297/297). Mean inference
  408.4 ms/frame; model load 14.5 s; peak RSS 837 MB.
- RT-DETRv2 (cached): TP 137, FP 320, FN 19, precision 0.300, recall 0.878,
  F1 0.447. Not re-run (optional environment has no torch).
- Tracking (RF tracker, 25 FPS): MOTA 0.462, MOTP 0.781, IDF1 0.767, ID
  switches 0, 13 unique tracks. RT tracker: MOTA 0.212, IDF1 0.590, ID switches
  11, 17 unique tracks.
- Counting: synthetic scenarios all passed. Real-clip run counted 1 crossing;
  real-world counting accuracy remains unvalidated.
- End-to-end video (30 frames, 1920x1080, tracking + analytics): 15.59 s,
  1.96 FPS, output and H.264 written.
- Quality: pytest 272 passed, 1 skipped; ruff check, ruff format, pip check all
  passed.
- Streamlit health check: `/_stcore/health` returned 200 OK.

Deliverables: `phase_16_final_report.md`, `completion_matrix.json`,
`reproducibility_report.json`, `detector_final_comparison.json`,
`tracking_final_evaluation.json`, `counting_final_evaluation.json`,
`performance_final_benchmark.json`, `test_results.json`,
`dependency_and_license_audit.md`, `remaining_limitations.md`,
`release_readiness_checklist.md`.

## Detector comparison (historical, invalid ground truth)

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

- Full pytest: 272 passed, 1 skipped (RT-DETRv2 environment has no torch).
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

- The original ground truth is invalid template data. The Phase 15 AI-generated
  labels (30 frames, 156 boxes, one AI reviewer) are the only usable labels and
  are preliminary. Independent recording-level generalization cannot be measured.
- Ground truth is limited to 34 distinct frames (historical count).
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

Phase 16 checks pass:
- `pytest -q`: 272 passed, 1 skipped.
- `ruff check .`: all checks passed.
- `ruff format --check .`: all files formatted.
- `pip check`: no broken requirements found.

However, these are code-quality checks only. Detection quality, ground-truth
coverage, tracking metric depth, counting validation, and RT-DETRv2 integration
remain limited (see `remaining_limitations.md`). The project is functional and
ready for code-level review, but results should not be claimed as production-
ready accuracy until human-verified ground truth and additional dataset
coverage are available.

Final deliverables are under `evaluation/real_world_annotation/results/phase_16_final_completion/` and ignored by Git.