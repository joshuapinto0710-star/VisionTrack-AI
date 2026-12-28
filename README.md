# VisionTrack AI

VisionTrack AI is a CPU-friendly computer vision application for object detection,
multi-object tracking, counting, video analytics, evaluation, and benchmarking.

The project runs on ordinary laptops without a GPU. It uses RF-DETR Nano for
detection, a standalone ByteTrack-style tracker for tracking, OpenCV for video
processing, Plotly for charts, and Streamlit for the dashboard.

> **Current status:** Phases 1-11 are implemented. The Streamlit dashboard is available
> with Overview, Image Detection, Video Analytics, Tracking and Counting, Analytics,
> and Evaluation and Benchmarks pages. Evaluation evidence is stored under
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

## Project structure

```text
VisionTrack-AI/
├── app.py                         # Streamlit dashboard entry point
├── config/
│   └── settings.py                # Central settings, environment loading, validation
├── dashboard/
│   ├── components.py              # Reusable Streamlit UI components
│   └── visualizations.py          # Plotly chart builders
├── docs/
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

### 1. Create the virtual environment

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

### 2. Install dependencies

For a CPU-only PyTorch build on Windows:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

`requirements.txt` installs the official `rfdetr` package without the optional
`rfdetr[plus]` extension. The project uses only the Apache-2.0 RF-DETR Nano
detection model.

### 3. Configure the environment

```bash
cp .env.example .env
```

Change values in `.env` only when the defaults do not fit. Do not commit `.env`.

The default detection model is:

```text
VT_MODEL_NAME=rf-detr-nano.pth
```

### 4. Download the RF-DETR Nano checkpoint (explicit step)

```bash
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

### Optional RT-DETRv2 backend

RT-DETRv2 is optional and is not the default. Its dependencies are separate from
the main environment because it needs `transformers` and a compatible CPU
PyTorch build. The checkpoints are stored under
`evaluation/real_world_annotation/results/experiment_06_rtdetrv2/model/`.

```bash
VT_DETECTOR_BACKEND=rtdetr python -m streamlit run app.py
```

If the optional dependencies are missing, the application raises a clear
`ModelError`. It does not fall back to RF-DETR silently.

FFmpeg is needed for browser-compatible H.264 video export. Without FFmpeg, the
processed video is still written with the default OpenCV codec.

## Dashboard launch

Start the dashboard from the project root:

```bash
python -m streamlit run app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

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

1. Open **Video Analytics**.
2. Upload a video.
3. Choose a processing mode.
4. For **Tracking + analytics**, configure the counting line if needed.
5. Click **Process video**.
6. Review the processed video, metrics, counts, charts, and download the result.

## Evaluation summary

Evaluation reports from Phases 1-10 are stored under
`evaluation/real_world_annotation/results/`.

- RF-DETR Nano on 30 frames: TP 16, FP 155, FN 100, precision 0.0936,
  recall 0.1379, F1 0.1115.
- RT-DETRv2 person/car on the same 30 frames: TP 15, FP 125, FN 101,
  precision 0.1071, recall 0.1293, F1 0.1172.
- Tracking: RF-DETR Nano MOTA -1.5345, MOTP 0.6197. IDF1 1.0 is degenerate
  because only 3 of 7 ground-truth identities were matched. HOTA was not
  evaluated.
- Counting: synthetic tests passed. No manually verified real-world crossing
  events were available, so real-world counting accuracy is unvalidated.
- Dataset: 34 distinct annotated frames, 132 annotations, 10 unique identities,
  person and car only. This is too small to show broad generalization.

## Evaluation and benchmarking

The **Evaluation and Benchmarks** page lists JSON, CSV, and Markdown reports from the
configured evaluation and report directories. It also runs a model-loading benchmark
only when you click **Run model loading benchmark**.

The benchmark measures model loading time on the current machine. It is not an
accuracy benchmark.

Detection and tracking metrics such as precision, recall, F1, AP, mAP, MOTA, MOTP,
and IDF1 require appropriate labelled ground-truth data. Missing metrics are not
treated as zero or fabricated. Synthetic test results are not real-world accuracy
results.

## Screenshots

The screenshots in `docs/screenshots/` show the dashboard. Some were captured
before the RF-DETR migration. Refresh them after UI changes.

Overview:

![Overview](docs/screenshots/overview.png)

Image detection:

![Image detection](docs/screenshots/image-detection.png)

Video analytics:

![Video analytics](docs/screenshots/video-analytics.png)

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

## Testing

Run all checks from the project root with the virtual environment active:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Tests use a fake RF-DETR model and synthetic images. They do not download weights
and do not need network access.

The suite covers configuration, validation, logging, file handling, preprocessing,
detection, RF-DETR result conversion, image processing, standalone tracking,
analytics, video processing, dashboard helpers, checkpoint download handling, and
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

## Release checks

The project was checked with:

- `pytest -q`: 242 passed, 1 skipped
- `ruff check .`: all checks passed
- `ruff format --check .`: all files formatted
- `pip check`: no broken requirements found

These checks show the code runs. They do not show that detection, tracking or
counting is accurate.
