# VisionTrack AI

VisionTrack AI is a CPU-friendly computer vision application for object detection,
multi-object tracking, counting, video analytics, evaluation, and benchmarking.

The project runs on ordinary laptops without a GPU. It uses RF-DETR Nano for
detection, a standalone ByteTrack-style tracker for tracking, OpenCV for video
processing, Plotly for charts, and Streamlit for the dashboard.

> **Current status:** Phases 1-16 are completed. The Streamlit dashboard is available
> with Overview, Image Detection, Video Detection, Tracking and Counting, Analytics,
> and Evaluation and Performance Reports pages. Evaluation evidence is stored under
> `evaluation/real_world_annotation/results/`.

## Objectives

- Build a clear, modular, and maintainable computer vision codebase.
- Run reliably on CPU-only machines with no NVIDIA GPU or CUDA.
- Support both image and video analysis through one pipeline.
- Produce useful counts, charts, and reports from detected and tracked objects.
- Measure model loading speed and support metric evaluation when labelled data is available.
- Keep all processing local. No external API calls are used at runtime.

## Key features

| Feature | Status |
| --- | --- |
| Centralized settings, validation, logging, and safe file handling | Implemented |
| RF-DETR Nano image detection with CPU default and lazy model loading | Implemented |
| Annotated image output | Implemented |
| Frame-by-frame video processing and annotated video output | Implemented |
| Standalone ByteTrack-style multi-object tracking | Implemented |
| Unique object counting and trajectories | Implemented |
| Autonomous AI annotation generation and quality control | Implemented |
| Webcam and RTSP capture helpers | Implemented |
| Performance presets (accuracy, balanced, speed) | Implemented |
| Directional IN/OUT counting with a configurable virtual line | Implemented |
| Streamlit dashboard for images, videos, tracking, analytics, and evaluation | Implemented |
| JSON, CSV, and Markdown evaluation reports | Implemented |
| Detection and tracking metric helpers | Implemented |
| CPU model-loading benchmark | Implemented |
| Automated test suite | Implemented |

## Architecture

```text
Input image or video
        |
        v
  Validation and preprocessing
        |
        v
  RF-DETR Nano detection (PyTorch, CPU by default)
        |
        v
  Standalone ByteTrack-style tracking (video modes)
        |
        v
  Counting, trajectories, and analytics
        |
        v
  Streamlit dashboard, files, and reports
```

```mermaid
flowchart TD
    A[Input image or video] --> B[Validation and preprocessing]
    B --> C[RF-DETR Nano detection]
    C --> D[Standalone ByteTrack-style tracking]
    D --> E[Counting, trajectories, analytics]
    E --> F[Streamlit dashboard, files, reports]
    C --> G[Optional RT-DETRv2 second detector]
    G --> H[AI consensus pseudo-labels]
```

## Screenshots

The following screenshots were captured from the running Streamlit application.

### Dashboard overview
![Dashboard overview](docs/screenshots/01-overview.png)

### Image detection
![Image detection](docs/screenshots/02-image-detection.png)

### Video detection
![Video detection](docs/screenshots/03-video-detection.png)

### Tracking and counting
![Tracking and counting](docs/screenshots/04-tracking-and-counting.png)

### Analytics
![Analytics](docs/screenshots/05-analytics.png)

### Model comparison
![Model comparison](docs/screenshots/06-model-comparison.png)

### Autonomous annotation results
![Autonomous annotation results](docs/screenshots/07-autonomous-annotation-results.png)

### Evaluation and performance reports
![Evaluation and performance reports](docs/screenshots/08-evaluation-and-performance-reports.png)

### Export centre
![Export centre](docs/screenshots/09-export-centre.png)

## Architecture diagram

![VisionTrack AI architecture](docs/assets/architecture/visiontrack-architecture.svg)

## Demonstration

A storyboard for a professional demonstration is available at
`docs/assets/demo/DEMO_STORYBOARD.md`. It describes the real application
workflow without fabricating results. A recorded walkthrough can be added
to `docs/assets/demo/` after capture.

## Project structure

```text
VisionTrack-AI/
├── app.py                         # Streamlit dashboard entry point
├── config/
│   └── settings.py                # Central settings, environment loading, validation
├── dashboard/
│   ├── components.py              # Reusable Streamlit UI components
│   └── visualizations.py          # Plotly chart builders
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI workflow
├── docs/
│   ├── assets/
│   │   ├── architecture/         # Architecture diagrams
│   │   ├── demo/                 # Demonstration storyboard
│   │   └── screenshots/          # Dashboard screenshots
│   ├── FINAL_PROJECT_REPORT.md    # Final technical report
│   ├── ground_truth.md            # Ground-truth annotation format
│   ├── licenses/                  # Third-party license texts
│   └── screenshots/               # Dashboard screenshots
├── scripts/
│   └── download_model.py          # Explicit RF-DETR Nano checkpoint download
├── src/
│   ├── detection/                 # RF-DETR detector and image preprocessing
│   ├── tracking/
│   │   ├── bytetrack.py           # Standalone clean-room ByteTrack-style tracker
│   │   └── tracker.py             # Project tracker wrapper and annotation
│   ├── analytics/                 # Counting, line crossing, trajectories, statistics
│   ├── processing/                # Image and video pipelines
│   └── evaluation/                # Metrics, benchmarks, reports
├── tests/                         # Pytest suite
├── THIRD_PARTY_NOTICES.md         # Third-party notices and license inventory
├── data/samples/                  # Sample inputs (ignored by Git except .gitkeep)
├── models/                        # Local model weights (ignored by Git)
├── outputs/                       # Generated outputs (ignored by Git except .gitkeep)
├── evaluation/                    # Evaluation artifacts (ignored by Git except .gitkeep)
├── requirements.txt
├── pyproject.toml
├── .env.example
└── .gitignore
```

## Technology stack

- Language: Python 3.12
- Detection: RF-DETR Nano (`rfdetr`, Apache-2.0)
- Tracking: standalone clean-room ByteTrack-style tracker in this repository
- Vision and arrays: OpenCV, NumPy, SciPy
- Data and charts: Pandas, Plotly
- Dashboard: Streamlit
- Deep learning: PyTorch, torchvision (CPU build)
- Quality: Pytest, Ruff
- Target hardware: CPU only

## Installation

### 1. Create the main virtual environment (RF-DETR Nano, default)

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows (Git Bash) or Linux/macOS:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Git Bash on Windows
source .venv/bin/activate       # Linux/macOS
```

### 2. Install common dependencies

For a CPU-only PyTorch build on Windows:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

`requirements.txt` installs the official `rfdetr` package without the optional
`rfdetr[plus]` extension. The project uses only the Apache-2.0 RF-DETR Nano
detection model.

### 3. Configure the environment

```powershell
cp .env.example .env
```

Change values in `.env` only when the defaults do not fit. Do not commit `.env`.

The default detection model is:

```text
VT_MODEL_NAME=rf-detr-nano.pth
```

### 4. Download the RF-DETR Nano checkpoint (explicit step)

```powershell
python scripts/download_model.py
```

This script downloads the official `rf-detr-nano.pth` checkpoint from Roboflow's
RF-DETR model repository into `models/`. The RF-DETR package verifies the
checkpoint MD5. The download is about 349 MB and was about 80 seconds on the
test machine, depending on network speed.

This step is optional for tests. Unit tests use a fake RF-DETR model and need no
weights. VisionTrack AI never downloads weights automatically during startup,
detection, or tests.

The checkpoint is not committed to Git. `models/` and `*.pth` are ignored.

### Optional RT-DETRv2 backend (separate environment)

RT-DETRv2 is optional and is not the default. It requires `transformers` and a
compatible CPU PyTorch build. These dependencies are now installed in the main
`.venv` as well, so RT-DETRv2 tests and inference run in the main environment.
The separate `.venv-rtdetr` environment remains supported for isolation.

#### Create the RT-DETRv2 environment

```powershell
python -m venv .venv-rtdetr
.venv-rtdetr\Scripts\Activate.ps1
```

#### Install common dependencies into `.venv-rtdetr`

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

#### Install RT-DETRv2-specific dependencies

```powershell
python -m pip install -r requirements-rtdetr.txt
```

#### Configure RT-DETRv2 environment variables

For a fresh RT-DETRv2 environment, set `VT_DETECTOR_BACKEND` to `rtdetr`:

```powershell
$env:VT_DETECTOR_BACKEND = "rtdetr"
```

To return to the default backend (RF-DETR Nano):

```powershell
Remove-Item Env:VT_DETECTOR_BACKEND
```

#### Launch with RT-DETRv2

```powershell
$env:VT_DETECTOR_BACKEND = "rtdetr"
.venv-rtdetr\Scripts\python.exe -m streamlit run app.py
```

If the optional dependencies are missing, the application raises a clear
`ModelError`. It does not fall back to RF-DETR silently.

FFmpeg is needed for browser-compatible H.264 video export. Without FFmpeg, the
processed video is still written with the default OpenCV codec.

## Dashboard launch

RF-DETR Nano (default), from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

RT-DETRv2 (separate environment):

```powershell
$env:VT_DETECTOR_BACKEND = "rtdetr"
.venv-rtdetr\Scripts\python.exe -m streamlit run app.py
```

Return to the default backend:

```powershell
Remove-Item Env:VT_DETECTOR_BACKEND
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

### Dashboard controls

- **Detector** sidebar: RF-DETR Nano or RT-DETRv2 (when its checkpoint exists).
- **Performance preset** sidebar: `balanced` (default), `accuracy`, or `speed`.
  Presets change the confidence threshold and the ByteTrack thresholds/buffer
  (`new_track_thresh` 0.30 / 0.35 / 0.45). No preset changes the model or drops
  target classes.
- **Target classes** sidebar: default is the six road-user classes
  (person, car, truck, bus, motorcycle, bicycle). Clear the selection to keep all
  classes returned by the detector. The filter is explicit and shown in the UI.
- **Confidence threshold** slider: overrides the preset threshold for the run.
- **Video Detection**: choose **Sample recording** (a recording from
  `data/samples/`) or upload a video; set Start frame and Maximum frames for
  long recordings; shows a progress bar, current frame, elapsed time, estimated
  remaining time and the latest annotated frame while processing. **Stop
  processing** finishes the current short chunk and keeps the partial video and
  results (marked interrupted). Also shows video metadata, detection/track
  metrics, peak active tracks, and download buttons for the processed video, a
  JSON summary and a CSV of crossing events. A changed input or setting clears
  the old result.
- **Tracking and Counting**: shows IN/OUT totals, per-class directional counts,
  the crossing event table (video, frame, timestamp, track, class, direction,
  confidence, line coordinates) and a timeline chart.
- **Analytics**: processing statistics, per-class counts, directional counts and
  the crossing timeline for the current run.
- **Evaluation and Performance Reports**: lists recent JSON, CSV and Markdown reports from
  the evaluation folders and runs the model-loading benchmark on request.

State is keyed by the uploaded file or sample name, mode, detector,
confidence, target classes, preset/tracker settings, start/maximum frames and
line coordinates, so a changed configuration never shows stale results from a
previous run. Tracking, Counting and Analytics show a "Most recent video run"
caption so older results are not mistaken for the current input.

## Image detection usage

Place an image in `data/samples/` or use any supported file: `jpg`, `jpeg`, `png`,
`bmp`, `webp`, or `tiff`.

From the dashboard:

1. Open **Image Detection**.
2. Upload an image.
3. Click **Run detection**.
4. Review the annotated image, detection count, inference time, class counts, and
   detection table.
5. Download the annotated image if needed.

From Python:

```python
from config.settings import load_settings
from src.processing.image_processor import process_image

settings = load_settings()
result = process_image("data/samples/test.png", settings=settings)
print(result.status, result.total_detections, result.inference_ms)
print("Saved:", result.annotated_image_path)
```

## Video modes

The dashboard supports three video modes:

- **Detection only**: runs RF-DETR Nano on each frame and writes an annotated video.
- **Tracking**: adds persistent track IDs and unique object counting.
- **Tracking + analytics**: adds counting, directional line crossing, trajectories,
  and an analytics summary.

From the dashboard:

1. Open **Video Detection**.
2. Choose **Sample recording** or upload a video.
3. Choose a processing mode.
4. For **Tracking + analytics**, configure the counting line if needed.
5. Set Start frame and Maximum frames for a short segment if needed.
6. Click **Process video**. Use **Stop processing** to stop safely and keep
   partial results.
7. Review the processed video, metrics, counts, charts, and download the result.

## Evaluation summary

Evaluation reports from Phases 1-15 are stored under
`evaluation/real_world_annotation/results/`.

**Latest check (Phase 15, AI-generated and AI-reviewed labels).** The original ground truth used by the historical rows below (frames 120-149) was later found to be misaligned template data. Those historical metrics are invalid and must not be used as accuracy claims. Phase 15 rebuilt the labels for frames 120-149 from the video frames with AI (30 frames, 156 boxes, one AI reviewer, no human verification):

- RF-DETR Nano (default threshold 0.25): TP 139, FP 79, FN 17, precision
  0.638, recall 0.891, F1 0.743, mean matched IoU 0.794. With non-target
  detections counted as background false positives: precision 0.468, F1 0.614.
- RT-DETRv2 R18VD (cached predictions, threshold 0.25): TP 137, FP 320,
  FN 19, precision 0.300, recall 0.878, F1 0.447.
- One recording only. Splits are time-ordered frames of the same clip, so
  independent recording-level generalization cannot be measured.
- These labels are AI-generated, not human ground truth. No human reviewer
  took part. Treat the numbers as preliminary.

Reports are in `evaluation/real_world_annotation/results/phase_15_ai_validation/` (ignored by Git). The historical rows below are kept for record only and are **invalid**.

Final deliverables are in `evaluation/real_world_annotation/results/final_project_completion/` and `evaluation/real_world_annotation/results/final_production_completion/` (ignored by Git).

**RT-DETRv2 status**: The optional RT-DETRv2 environment (`.venv-rtdetr`) now has PyTorch 2.16.0+cpu installed. RT-DETRv2 model loads and runs inference. All 15 RT-DETRv2 tests pass. RF-DETR Nano remains the default.

**Latest check (Phase 16, final completion).** Phase 16 re-ran the full pipeline once more and produced final deliverables under `evaluation/real_world_annotation/results/phase_16_final_completion/` (ignored by Git):

- Annotation audit: 156 annotations, 0 issues.
- RF-DETR Nano (threshold 0.25): TP 139, FP 79, FN 17, precision 0.638,
  recall 0.891, F1 0.743, mean matched IoU 0.794. Reproduced the Phase 15 cache
  exactly (297/297 predictions matched). Mean inference 408.4 ms/frame on CPU.
- RT-DETRv2 (cached): TP 137, FP 320, FN 19, precision 0.300, recall 0.878,
  F1 0.447. RT-DETRv2 was not re-run (no torch in the optional environment).
- Tracking (RF-DETR tracker, 25 FPS): MOTA 0.462, MOTP 0.781, IDF1 0.767,
  ID switches 0, 13 unique tracks. RT-DETR tracker: MOTA 0.212, IDF1 0.590,
  ID switches 11, 17 unique tracks.
- Counting: synthetic scenarios all passed. Real-clip run counted 1 crossing;
  real-world counting accuracy remains unvalidated (no verified crossing labels).
- End-to-end video pipeline (30 frames, 1920x1080, tracking + analytics): 15.59 s,
  1.96 FPS, output and H.264 conversion written.
- Quality tools: pytest 272 passed, 1 skipped; ruff check, ruff format, pip check all passed.
- Release readiness checklist: `release_readiness_checklist.md` in the Phase 16 folder.

- (Historical, invalid ground truth) RF-DETR Nano on 30 frames: TP 16, FP 155, FN 100, precision 0.0936,
  recall 0.1379, F1 0.1115.
- RT-DETRv2 person/car on the same 30 frames: TP 15, FP 125, FN 101,
  precision 0.1071, recall 0.1293, F1 0.1172.
- Tracking: RF-DETR Nano MOTA -1.5345, MOTP 0.6197. IDF1 1.0 is degenerate
  because only 3 of 7 ground-truth identities were matched. HOTA was not
  evaluated.
- Counting: synthetic tests passed. No manually verified real-world crossing
  events were available, so real-world counting accuracy is unvalidated.
- (Historical) Dataset: 34 distinct annotated frames, 132 annotations, 10 unique identities,
  person and car only. This is too small to show broad generalization.

## Counting events

Each crossing event records: video name, source frame index, timestamp in seconds,
counter frame, track ID, class, direction, the last outside-dead-zone centre used
for the intersection test (`from`), the current centre (`to`), the frame gap, the
last track confidence, track hits, crossing-line coordinates, and dead-zone width.

The intersection test is a finite line-segment test, so horizontal, vertical and
diagonal lines work and crossings beyond the drawn segment are ignored. A short
dead zone prevents flicker counts while an object sits on the line.

Counting uses one ObjectCounter instance per video run, so no state leaks between
videos.

### Tracker start threshold and multiple lines

`new_track_thresh` (`VT_NEW_TRACK_THRESH`, default 0.35) is the real track
start threshold: an unused detection at or above it can start a tentative
track, which is confirmed by the next matched detection at or above the same
threshold. It may be lower than `track_high_thresh` (0.50). The defaults were
chosen from a measured trade-off; see
`evaluation/final_engineering_completion/tracking_defect_investigation.md`.
Run diagnostics are stored in `tracking_diagnostics` in the summary JSON.

Library callers can use several counting lines:

```python
counter = ObjectCounter(
    lines=[
        CountingLine(start=(0, 300), end=(1280, 300), name="upper"),
        CountingLine(start=(0, 420), end=(1280, 420), name="lower"),
    ]
)
```

This gives `per_line_counts`, `countings_by_line`, a `line` field in each
event and `line:<name>:in` / `line:<name>:out` CSV columns. The dashboard
configures one line.

Engine and script runs keep all detector classes unless `VT_TARGET_CLASSES` is
set. The dashboard applies the six road-user classes by default.

## Evaluation and benchmarking

The **Evaluation and Performance Reports** page lists JSON, CSV, and Markdown reports from the
configured evaluation and report directories. It also runs a model-loading benchmark
only when you click **Run model loading benchmark**.

The benchmark measures model loading time on the current machine. It is not an
accuracy benchmark.

Detection and tracking metrics such as precision, recall, F1, AP, mAP, MOTA, MOTP,
and IDF1 require appropriate labelled ground-truth data. Missing metrics are not
treated as zero or fabricated. Synthetic test results are not real-world accuracy
results.

## CPU benchmark results

These measurements were taken on the test machine with the real RF-DETR Nano
checkpoint and CPU-only PyTorch:

- CPU: Intel 4 physical cores / 8 logical processors
- RAM: 16 GB
- OS: Windows 11
- PyTorch: 2.16.0+cpu
- RF-DETR: 1.14.1
- Model: `rf-detr-nano.pth` (about 349 MB)

Measured results:

| Measurement | Result |
| --- | --- |
| First checkpoint download | about 80 seconds on the test connection |
| Warm model load from local checkpoint | about 5.2 seconds |
| Warmed image inference on `data/samples/test.png` | mean 414 ms; 3 runs: 375, 423, 445 ms |
| Synthetic video frame processing | 398-514 ms per frame; mean 458 ms |
| Synthetic video processing rate | about 2.18 FPS |
| Process memory after model load | about 805 MB RSS |
| Peak process memory during test | about 830 MB |

The synthetic video test used 6 frames created from the sample image. The
results are CPU measurements on this machine, not accuracy claims.

Historical YOLOv8n reference measurements from before the migration were about
72 ms for warmed image inference and 144 ms per frame in a synthetic video test.
RF-DETR Nano is slower on CPU, but it ran reliably in the feasibility test and
completed image detection, video processing, tracking, counting, and analytics.
The application keeps the CPU-only default and does not require CUDA.

## Diagnostics and reproducible benchmarks

```powershell
# Environment, interpreter, imports, backend, checkpoint status
.venv\Scripts\python.exe scripts/check_environment.py
$env:VT_DETECTOR_BACKEND = "rtdetr"
.venv-rtdetr\Scripts\python.exe scripts/check_environment.py
Remove-Item Env:VT_DETECTOR_BACKEND

# Visit every dashboard page with Streamlit AppTest
.venv\Scripts\python.exe scripts/check_dashboard_pages.py
$env:VT_DETECTOR_BACKEND = "rtdetr"
.venv-rtdetr\Scripts\python.exe scripts/check_dashboard_pages.py
Remove-Item Env:VT_DETECTOR_BACKEND

# CPU detection / tracking benchmark for one backend (writes JSON)
.venv\Scripts\python.exe scripts/ultimate_benchmark.py --mode detection --frames 25 --out evaluation/ultimate_release_candidate/_rf_detection.json
$env:VT_DETECTOR_BACKEND = "rtdetr"
.venv-rtdetr\Scripts\python.exe scripts/ultimate_benchmark.py --mode detection --frames 25 --out evaluation/ultimate_release_candidate/_rt_detection.json
Remove-Item Env:VT_DETECTOR_BACKEND

# Investigate the April 26 line-crossing event
.venv\Scripts\python.exe scripts/investigate_crossing.py --out evaluation/ultimate_release_candidate/crossing_investigation.json
```

Both detectors are compared on the same sampled source frames with the same
confidence threshold and the same six-class filter. Latency, model load time,
peak RAM, CPU usage, empty frames, class counts and confidence statistics are
recorded in the JSON output. No accuracy metric is produced because there is no
independent labelled ground truth.

## Autonomous AI-only annotation

VisionTrack AI no longer requires human annotation or human review. Detector
outputs from RF-DETR Nano and RT-DETRv2 are combined automatically into
consensus annotations with uncertainty categories.

1. Cached RF-DETR and RT-DETRv2 predictions are stored under
   `evaluation/real_world_production/accuracy_validation/annotation/`.
2. Run `PYTHONPATH=. .venv/Scripts/python scripts/run_autonomous_annotation.py`.
3. Results are written under
   `evaluation/real_world_production/accuracy_validation/annotation/autonomous/`,
   including `autonomous_summary.json`, per-video proposal files, and
   `uncertainty_report.json`.
4. Open the Streamlit `Autonomous Annotation Results` page to inspect the
   category counts.

The AI consensus and pseudo-labels are not independent human-verified ground
truth. Historical annotation and review files are preserved, but the active
dashboard does not provide a manual review workflow.

## Testing

Run all checks from the project root with the virtual environment active:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m pip check
.venv-rtdetr\Scripts\python.exe -m pytest tests/test_rtdetr_detector.py -q
.venv-rtdetr\Scripts\python.exe -m pip check
```

Tests use a fake RF-DETR model and synthetic images. They do not download weights
and do not need network access.

The suite covers configuration, validation, logging, file handling, preprocessing,
detection, target-class filtering, RF-DETR result conversion, image processing,
standalone tracking, analytics, counting event provenance, line geometry, video
processing progress/segments/interruption, dashboard helpers, checkpoints, and
evaluation utilities.

## Hardware requirements

- CPU-only operation is supported and is the default.
- No NVIDIA GPU or CUDA is required.
- PyTorch CPU builds are recommended on machines without CUDA.
- At least 8 GB of RAM is recommended. The RF-DETR Nano test used about 805 MB
  RSS after loading and about 830 MB peak RSS.
- Memory and speed depend on the model size and video resolution.

## Known limitations

- RF-DETR Nano is slower than YOLOv8n on CPU. The measured synthetic video rate
  was about 2.18 FPS.
- Accuracy claims require a real labelled evaluation dataset.
- Synthetic test videos are useful for pipeline checks but do not represent
  real-world detection accuracy.
- Model weights are not included in the repository and must be downloaded separately.
- Large videos are processed frame by frame, so processing time depends on the
  machine and video size.
- `VT_IOU_THRESHOLD` is retained for configuration compatibility. RF-DETR is an
  end-to-end detector and does not use an NMS IoU threshold.
- Some screenshots were captured before the RF-DETR migration.
- Real-world detection, tracking and counting accuracy are limited and not
  suitable for production claims.

## Licensing and third-party notices

- VisionTrack AI's own source code is released under the MIT License. See `LICENSE`.
- Third-party dependencies, model weights, and their licences remain governed by
  their own terms and are documented in `THIRD_PARTY_NOTICES.md`.
- RF-DETR and the RF-DETR Nano detection model are Apache-2.0. See
  https://github.com/roboflow/rf-detr and https://rfdetr.roboflow.com/.
- ByteTrack is attributed to Yifu Zhang et al. The original reference repository
  is MIT-licensed. VisionTrack AI uses a clean-room implementation and does not
  copy the GPL-3.0-derived DeepSORT Kalman filter from that repository.
- Third-party notices and the dependency license inventory are in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Full license texts for the main third-party notices are in `docs/licenses/`.
- Do not commit model weights, generated outputs, local environment files, or
  unverified sample images.

The dependency tree was inspected for the current environment. No AGPL or GPL
package remains after removing the Ultralytics packages. This is an engineering
inventory, not legal advice, and it does not clear the project for publication.

## Recording-level splits

Frames from one recording are correlated, so a per-frame random split would leak
the same recording across train, validation, and test. `src/evaluation/splits.py`
provides `recording_grouped_split`, which assigns every frame of a recording to
exactly one split. By default it orders recordings by their earliest timestamp so
train uses earlier recordings and test uses later ones. Tests for group isolation,
temporal ordering, determinism, and invalid input are in `tests/test_splits.py`.

The current annotation evaluation still uses frames from one recording only, so
it cannot measure recording-level generalization. This utility is provided for
future multi-recording datasets; it does not change the existing single-recording
results.

## Troubleshooting

- **`ModelError: Model weights not found`**: run `python scripts/download_model.py`
  in the active environment, or set `VT_MODEL_PATH` to the checkpoint file.
- **`ModelError` about RT-DETRv2 / transformers**: use `.venv-rtdetr` and install
  `requirements-rtdetr.txt` after `requirements.txt`. Do not install it into `.venv`.
- **`ModuleNotFoundError: streamlit` or `plotly`**: `pip install -r requirements.txt`
  in the active environment (both are declared there).
- **Port 8501 already in use**: stop the other Streamlit process or run
  `python -m streamlit run app.py --server.port 8502`.
- **Video is slow on CPU**: use the `speed` preset, shorter clips, or the
  `--start-frame` / `--max-frames` options in the benchmark/processor. RT-DETRv2 is
  about 2.3x slower than RF-DETR Nano on this CPU.
- **No video preview in the browser**: FFmpeg is needed for H.264 conversion. The
  annotated MP4 is still written with the OpenCV codec.
- **Browser UI objects detected as road users**: keep the default six road-user
  target classes in the sidebar, or clear the selection to see all classes.

## Release checks

The project was checked in the final engineering completion phase (see
`evaluation/final_engineering_completion/test_results.md` for exact numbers):

- Main `.venv`: 342 passed, 1 skipped
- `.venv-rtdetr`: 15 passed
- `ruff check .`: all checks passed; `ruff format --check .`: 63 files formatted
- `pip check`: no broken requirements found in either environment
- Dashboard page check (`scripts/check_dashboard_pages.py`): 0 exceptions in
  both environments

The project was also checked with the release-candidate suite (see
`evaluation/ultimate_release_candidate/test_results.md` for exact numbers):

- Main `.venv`: 316 passed, 1 skipped
- `.venv-rtdetr`: 15 passed
- `ruff check .`: all checks passed
- `ruff format --check .`: all files formatted
- `pip check`: no broken requirements found in either environment

These checks show the code runs. They do not show that detection, tracking or
counting is accurate. Independent accuracy validation requires labelled data that
is not available in this repository.

## Local RTSP replay (simulated CCTV)

1. Start the replay server and publish a video:
   ```
   python scripts/start_rtsp_replay.py --video "data/evaluation videos/2024-04-30 15-59-50.mp4" --stream traffic
   ```
2. In the dashboard, open "Live RTSP Camera" and connect to
   `rtsp://127.0.0.1:8554/traffic`.
3. Press Ctrl+C in the replay terminal to stop.

MediaMTX binary is in `tools/mediamtx/` (downloaded). No physical camera required.
