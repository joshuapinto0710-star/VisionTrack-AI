# Ground-truth evaluation foundation

This document describes the minimal manual ground-truth format used by
VisionTrack AI. It does not include real annotations. Real evaluation results
require annotations that you create from a real video.

## Schema version

Current schema version: `1.0`

## JSON format

```json
{
  "schema_version": "1.0",
  "video": "real_world_traffic.mp4",
  "width": 1920,
  "height": 1080,
  "fps": 25.0,
  "frames": [
    {
      "frame_index": 0,
      "annotations": [
        {
          "object_id": 1,
          "label": "car",
          "box": [100.0, 200.0, 260.0, 320.0],
          "crossing": null
        }
      ]
    }
  ]
}
```

Field rules:

- `schema_version`: required string. Supported value: `1.0`.
- `video`: optional video file name.
- `width`, `height`: optional positive integers. When present, boxes must fit inside them.
- `fps`: optional positive number.
- `frames`: required list.
- `frame_index`: required non-negative integer. Frame indices must be unique.
- `annotations`: required list for each frame. An empty list is valid.
- `object_id`: required integer. IDs must be unique within one frame. The same ID may appear in multiple frames for the same object.
- `label`: required non-empty string.
- `box`: required list of four finite numbers: `[x1, y1, x2, y2]`. The box must have positive width and height.
- `crossing`: optional. Use `null`, `"in"`, or `"out"`.

Accepted aliases are documented in `src/evaluation/ground_truth.py`. The canonical keys above are recommended.

## How to annotate a real video

1. Choose a short representative clip from a real video.
2. Extract frames with OpenCV or another local tool.
3. For each selected frame, draw or record one bounding box per visible object.
4. Assign a stable `object_id` to each physical object across frames.
5. Set `label` to the object class.
6. Set `crossing` only when that object crosses the configured counting line in that frame.
7. Save the JSON file outside generated output folders, for example under `evaluation/`.
8. Do not edit or overwrite existing videos, models, or outputs.

## How to run evaluation

Load the file and convert it to the shapes used by the existing metrics:

```python
from src.evaluation.ground_truth import (
    load_ground_truth,
    detection_ground_truth_for_frame,
    tracking_ground_truth_frames,
    counting_ground_truth,
)
from src.evaluation.metrics import evaluate_detections, evaluate_tracking

ground_truth = load_ground_truth("evaluation/my_video_ground_truth.json")
frame_index = 0

detection_metrics = evaluate_detections(
    predictions_for_frame,
    detection_ground_truth_for_frame(ground_truth, frame_index),
)

tracking_metrics = evaluate_tracking(
    tracking_ground_truth_frames(ground_truth),
    predictions_by_frame,
)

counting_summary = counting_ground_truth(ground_truth)
```

`predictions_for_frame` and `predictions_by_frame` must come from an actual pipeline run. Do not fabricate them.

Counting has no standard metric helper in this project yet. Compare `counting_summary` with pipeline counts manually and record differences as errors.

## Sampled ground-truth validation dataset (100 frames)

A manageable, statistically sensible validation set is created by
`scripts/sample_ground_truth_frames.py`. The script:

- selects 25 frames from each of the four videos in `data/evaluation videos/`
- uses reproducible stratified temporal sampling across each video duration
- uses a fixed random seed (2026) documented in the manifest
- avoids nearly identical neighbouring frames by enforcing a minimum frame gap
  (relaxed only when the video is too short)
- stores frames under `evaluation/.../annotation/verified_review/frames/`
- stores RF-DETR AI suggestions under `.../verified_review/ai_suggestions/`
- initialises `.../verified_review/sampled_review_state.json`

Human review is no longer part of the active workflow. Historical sampled review
files are preserved, but autonomous AI consensus annotations are generated under
`annotation/autonomous/`. Each frame is shown one at a time. AI
proposals are suggestions only. The reviewer can approve, correct, reject,
add missed objects, or mark objects uncertain. Progress is saved to
`sampled_review_state.json`, so reviewed frames are not requested again after
a restart.

Provenance values stored per annotation:

- `ai_proposal`: AI suggestion not yet reviewed
- `human_approved`: reviewer accepted an AI suggestion unchanged
- `human_corrected`: reviewer changed class or box
- `human_added`: reviewer added a missed detection
- `uncertain`: genuinely ambiguous object not forced to a decision

Final verified data is exported separately (never overwriting historical
ground truth or AI proposal files). Tracking IDF1, MOTA, and counting accuracy
are not claimed unless identity and crossing ground truth is also verified.

### Limitations

- 100 frames is a small sample; metrics have wide confidence intervals.
- Temporal sampling covers the video duration but may miss rare events.
- AI suggestions may bias the reviewer; review carefully.
- No identity/crossing ground truth is collected by this workflow, so tracking
  and counting metrics remain unavailable.
- mAP is computed only where supported by the project metrics helpers.

## Unavailable metrics

If no ground truth is available, report detection, tracking, counting, MOTA, MOTP, IDF1, and related metrics as unavailable. Do not report them as zero or as measured accuracy.
