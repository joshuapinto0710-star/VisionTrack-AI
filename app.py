"""VisionTrack AI Streamlit dashboard."""

from __future__ import annotations

import contextlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from config.settings import format_settings_summary, load_settings
from dashboard.components import (
    render_detection_table,
    render_empty_state,
    render_error,
    render_header,
    render_metric_row,
    render_success,
)
from dashboard.visualizations import (
    build_count_chart,
    build_crossing_timeline,
    build_directional_chart,
    build_processing_chart,
)
from src.analytics.counter import CountingLine
from src.detection.preprocessing import validate_frame
from src.exceptions import (
    FileHandlingError,
    ModelError,
    ProcessingError,
    ValidationError,
    VisionTrackError,
)
from src.file_utils import ensure_directories
from src.processing.image_processor import process_image
from src.processing.performance import PRESETS, apply_preset
from src.processing.video_processor import (
    VideoProcessingSession,
    get_video_metadata,
    process_video,
)


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(validate_frame(image), cv2.COLOR_BGR2RGB)


def _read_uploaded_image(uploaded_file: Any) -> np.ndarray | None:
    data = uploaded_file.getvalue()
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return image


class LocalVideoFile:
    """File-like wrapper for a bundled sample recording."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size

    def getvalue(self) -> bytes:
        return self.path.read_bytes()


def _sample_video_paths(settings: Any) -> list[Path]:
    """Return bundled sample recordings in a stable order."""
    data_dir = Path(getattr(settings, "data_dir", "data"))
    candidate = data_dir / "samples"
    if not candidate.is_dir():
        candidate = Path("data") / "samples"
    if not candidate.is_dir():
        return []
    return sorted(
        path
        for path in candidate.iterdir()
        if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    )


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
_TEMP_PREFIX = "vt_upload_"


def _upload_name(uploaded_file: Any) -> str:
    """Return only the file name part of an uploaded file name."""
    raw = str(getattr(uploaded_file, "name", "") or "").replace("\\", "/")
    return Path(raw).name


def _safe_stem(name: str, default: str = "upload") -> str:
    """Return a short file-name stem that is safe on every platform."""
    stem = Path(str(name or "").replace("\\", "/").split("/")[-1]).stem
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem).strip("_")
    return cleaned[:80] or default


def validate_uploaded_file(
    uploaded_file: Any,
    allowed_formats: tuple[str, ...] | list[str],
    kind: str,
) -> str:
    """Check an uploaded file's extension and size before it is written to disk."""
    name = _upload_name(uploaded_file)
    allowed = tuple(str(fmt).lower() for fmt in allowed_formats)
    suffix = Path(name).suffix.lower()
    if suffix not in allowed:
        raise ValidationError(
            f"Unsupported {kind} format {suffix or '(none)'!r}. Allowed: {', '.join(allowed)}"
        )
    size = getattr(uploaded_file, "size", None)
    if isinstance(size, int):
        if size <= 0:
            raise ValidationError(f"The uploaded {kind} file is empty.")
        if size > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise ValidationError(
                f"The uploaded {kind} file is too large ({size} bytes). The limit is {limit_mb} MB."
            )
    return suffix


def _save_upload_to_temp(uploaded_file: Any, suffix: str) -> Path:
    """Write an uploaded file to a private temp folder, keeping its safe name."""
    directory = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
    path = directory / f"{_safe_stem(_upload_name(uploaded_file))}{suffix}"
    try:
        path.write_bytes(uploaded_file.getvalue())
    except Exception:
        with contextlib.suppress(OSError):
            directory.rmdir()
        raise
    return path


def _cleanup_path(path: str | Path | None) -> None:
    if path is None:
        return
    target = Path(path)
    with contextlib.suppress(OSError):
        target.unlink(missing_ok=True)
    if target.parent.name.startswith(_TEMP_PREFIX):
        with contextlib.suppress(OSError):
            target.parent.rmdir()


def _upload_source_path(uploaded_file: Any, suffix: str) -> tuple[Path, bool]:
    """Return a path for the upload and whether the app owns (must delete) it.

    Bundled sample recordings are used in place so large files are not copied.
    """
    original = getattr(uploaded_file, "path", None)
    if isinstance(original, Path) and original.is_file():
        return original, False
    return _save_upload_to_temp(uploaded_file, suffix), True


def _image_counts(result: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in getattr(result, "detections", ()):
        label = getattr(detection, "label", "unknown")
        counts[label] = counts.get(label, 0) + 1
    return counts


def _video_counts(result: Any) -> dict[str, int]:
    counts = getattr(result, "unique_counts", None)
    if isinstance(counts, dict) and counts:
        return counts
    counts = getattr(result, "counts_by_class", None)
    if isinstance(counts, dict) and counts:
        return counts
    return {}


ROAD_USER_CLASSES = ["person", "car", "truck", "bus", "motorcycle", "bicycle"]


def summarize_video_result(result: Any) -> dict[str, Any]:
    """Return a JSON-friendly summary of one video processing result."""
    analytics = getattr(result, "analytics_result", None)
    if analytics is not None and hasattr(analytics, "to_dict"):
        payload = dict(analytics.to_dict())
    else:
        payload = {}
    payload.update(
        {
            "video": Path(str(getattr(result, "video_path", "") or "")).name,
            "frames_processed": getattr(result, "frames_processed", 0),
            "total_frames": getattr(result, "total_frames", 0),
            "total_detections": getattr(result, "total_detections", 0),
            "empty_detection_frames": getattr(result, "empty_detection_frames", 0),
            "average_inference_ms": getattr(result, "average_inference_ms", 0.0),
            "processing_seconds": getattr(result, "processing_seconds", 0.0),
            "processing_fps": getattr(result, "processing_fps", 0.0),
            "unique_tracks": getattr(result, "unique_tracks", 0),
            "unique_counts": _video_counts(result),
            "total_crossings": getattr(result, "total_crossings", 0),
            "in_count": getattr(result, "in_count", 0),
            "out_count": getattr(result, "out_count", 0),
            "directional_counts": getattr(result, "directional_counts", {}),
            "per_line_counts": getattr(result, "per_line_counts", {}),
            "crossing_events": getattr(result, "crossing_events", []),
            "max_active_tracks": getattr(result, "max_active_tracks", 0),
            "average_active_tracks": getattr(result, "average_active_tracks", 0.0),
            "tracking_diagnostics": getattr(result, "tracking_diagnostics", {}),
            "interrupted": getattr(result, "interrupted", False),
            "started_from_frame": getattr(result, "started_from_frame", 0),
        }
    )
    return payload


def crossing_events_csv(events: list[dict[str, Any]]) -> str:
    """Return crossing events as CSV text for download."""
    import csv
    import io

    columns = [
        "event_id",
        "video",
        "source_frame",
        "timestamp_seconds",
        "track_id",
        "label",
        "direction",
        "confidence",
        "from_x",
        "from_y",
        "to_x",
        "to_y",
        "line_x1",
        "line_y1",
        "line_x2",
        "line_y2",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for event in events:
        line = event.get("line") or {}
        start = line.get("start") or [None, None]
        end = line.get("end") or [None, None]
        origin = event.get("from") or [None, None]
        target = event.get("to") or [None, None]
        writer.writerow(
            {
                "event_id": event.get("event_id"),
                "video": event.get("video"),
                "source_frame": event.get("source_frame"),
                "timestamp_seconds": event.get("timestamp_seconds"),
                "track_id": event.get("track_id"),
                "label": event.get("label"),
                "direction": event.get("direction"),
                "confidence": event.get("confidence"),
                "from_x": origin[0],
                "from_y": origin[1],
                "to_x": target[0],
                "to_y": target[1],
                "line_x1": start[0],
                "line_y1": start[1],
                "line_x2": end[0],
                "line_y2": end[1],
            }
        )
    return buffer.getvalue()


def video_summary_markdown(summary: dict[str, Any]) -> str:
    """Return a short Markdown report for one video run."""
    lines = [
        "# VisionTrack AI video summary",
        "",
        f"- Video: {summary.get('video') or 'unknown'}",
        f"- Frames processed: {summary.get('frames_processed', 0)}",
        f"- Total frames in source: {summary.get('total_frames', 0)}",
        f"- Start frame: {summary.get('started_from_frame', 0)}",
        f"- Total detections: {summary.get('total_detections', 0)}",
        f"- Empty detection frames: {summary.get('empty_detection_frames', 0)}",
        f"- Unique tracks: {summary.get('unique_tracks', 0)}",
        f"- Peak active tracks: {summary.get('max_active_tracks', 0)}",
        f"- Processing seconds: {summary.get('processing_seconds', 0.0)}",
        f"- Processing FPS: {summary.get('processing_fps', 0.0)}",
        f"- Interrupted (partial): {'yes' if summary.get('interrupted') else 'no'}",
        f"- Total crossings: {summary.get('total_crossings', 0)} "
        f"(IN {summary.get('in_count', 0)}, OUT {summary.get('out_count', 0)})",
        "",
        "## Unique counts by class",
        "",
    ]
    counts = summary.get("unique_counts") or {}
    if isinstance(counts, dict) and counts:
        lines += ["| class | unique |", "| --- | --- |"]
        lines += [f"| {key} | {value} |" for key, value in counts.items()]
    else:
        lines.append("No tracked objects.")
    directional = summary.get("directional_counts") or {}
    if isinstance(directional, dict) and directional:
        lines += [
            "",
            "## Directional counts by class",
            "",
            "| class | in | out | total |",
            "| --- | --- | --- | --- |",
        ]
        for label, values in directional.items():
            values = values or {}
            lines.append(
                f"| {label} | {int(values.get('in', 0))} | {int(values.get('out', 0))} "
                f"| {int(values.get('total', 0))} |"
            )
    events = summary.get("crossing_events") or []
    if events:
        lines += [
            "",
            "## Crossing events",
            "",
            "| event | frame | time (s) | track | class | direction |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for event in events:
            lines.append(
                f"| {event.get('event_id')} | {event.get('source_frame')} "
                f"| {event.get('timestamp_seconds')} | {event.get('track_id')} "
                f"| {event.get('label')} | {event.get('direction')} |"
            )
    return "\n".join(lines) + "\n"


def _uploaded_video_dimensions(uploaded_file: Any) -> tuple[int, int] | None:
    """Read width and height from an uploaded video without processing it."""
    if uploaded_file is None:
        return None
    suffix = Path(_upload_name(uploaded_file)).suffix.lower() or ".mp4"
    temp_path, owned_temp = _upload_source_path(uploaded_file, suffix)
    try:
        metadata = get_video_metadata(temp_path)
    except (OSError, ProcessingError, ValidationError, FileHandlingError, ValueError):
        return None
    finally:
        if owned_temp:
            _cleanup_path(temp_path)

    width = getattr(metadata, "width", None)
    height = getattr(metadata, "height", None)
    if not isinstance(width, int) or not isinstance(height, int):
        return None
    if width < 1 or height < 1:
        return None
    return width, height


def default_counting_line(width: int, height: int) -> tuple[int, int, int, int]:
    """Return a full-width horizontal line at the vertical middle of a video."""
    if not isinstance(width, int) or not isinstance(height, int):
        raise ValidationError("Video width and height must be integers")
    if width < 1 or height < 1:
        raise ValidationError(f"Video dimensions must be positive, got {width}x{height}")
    y_position = height // 2
    return 0, y_position, width, y_position


def _coerce_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be an integer")
    number = int(value)
    if number != value:
        raise ValidationError(f"{name} must be an integer")
    return number


def validate_counting_line(
    line_coordinates: Any,
    video_width: int,
    video_height: int,
) -> tuple[int, int, int, int]:
    """Validate a counting line against video dimensions."""
    if not isinstance(line_coordinates, (tuple, list)) or len(line_coordinates) != 4:
        raise ValidationError("A counting line must contain four coordinates")
    video_width = _coerce_dimension(video_width, "video_width")
    video_height = _coerce_dimension(video_height, "video_height")
    if video_width < 1 or video_height < 1:
        raise ValidationError(
            f"Video dimensions must be positive, got {video_width}x{video_height}"
        )

    x1 = _coerce_dimension(line_coordinates[0], "x1")
    y1 = _coerce_dimension(line_coordinates[1], "y1")
    x2 = _coerce_dimension(line_coordinates[2], "x2")
    y2 = _coerce_dimension(line_coordinates[3], "y2")

    if not (0 <= x1 <= video_width and 0 <= x2 <= video_width):
        raise ValidationError("Counting-line x coordinates must be inside the video width")
    if not (0 <= y1 <= video_height and 0 <= y2 <= video_height):
        raise ValidationError("Counting-line y coordinates must be inside the video height")
    if (x1, y1) == (x2, y2):
        raise ValidationError("Counting-line start and end must be different")
    return x1, y1, x2, y2


def resolve_counting_line(
    line_coordinates: Any,
    video_width: int,
    video_height: int,
    *,
    enabled: bool = True,
) -> tuple[int, int, int, int] | None:
    """Resolve a dashboard counting line, or return None when disabled."""
    if not enabled:
        return None
    if line_coordinates is None:
        line_coordinates = default_counting_line(video_width, video_height)
    return validate_counting_line(line_coordinates, video_width, video_height)


# Backward/alternative names used by tests and callers.
default_line = default_counting_line
default_counting_line_for_video = default_counting_line
validate_line = validate_counting_line
resolve_line = resolve_counting_line


def load_dashboard_settings() -> Any:
    settings = load_settings()
    settings.validate()
    ensure_directories(settings)
    return settings


def apply_dashboard_overrides(
    settings: Any,
    *,
    detector_choice: str | None = None,
    confidence_threshold: float | None = None,
) -> Any:
    """Return settings with the detector and confidence chosen in the sidebar."""
    updates: dict[str, Any] = {}
    if detector_choice is not None:
        if detector_choice.startswith("RT-DETRv2"):
            updates["detector_backend"] = "rtdetr"
        elif detector_choice.startswith("RF-DETR"):
            updates["detector_backend"] = "rf_detr"
        else:
            raise ValidationError(f"Unknown detector choice: {detector_choice!r}")
    if confidence_threshold is not None:
        value = float(confidence_threshold)
        if not 0.0 <= value <= 1.0:
            raise ValidationError(f"confidence_threshold must be between 0.0 and 1.0, got {value}")
        updates["confidence_threshold"] = value
        updates["rtdetr_confidence_threshold"] = value
    if not updates:
        return settings
    updated = replace(settings, **updates)
    updated.validate()
    return updated


def run_image_detection(uploaded_file: Any, settings: Any) -> dict[str, Any]:
    suffix = validate_uploaded_file(uploaded_file, settings.image_formats, "image")
    output_name = f"{_safe_stem(_upload_name(uploaded_file), 'image')}_annotated.jpg"
    temp_path = _save_upload_to_temp(uploaded_file, suffix)
    try:
        result = process_image(temp_path, settings=settings, output_filename=output_name)
        annotated_path = getattr(result, "annotated_image_path", None)
        annotated = None
        if annotated_path is not None and Path(annotated_path).exists():
            annotated = cv2.imread(str(annotated_path), cv2.IMREAD_COLOR)
        return {"result": result, "annotated": annotated, "annotated_path": annotated_path}
    finally:
        _cleanup_path(temp_path)


def run_video_processing(
    uploaded_file: Any,
    settings: Any,
    *,
    mode: str,
    counting_line_enabled: bool,
    line_coordinates: tuple[int, int, int, int],
    in_side: int = 1,
    progress_callback: Any = None,
    start_frame: int = 0,
    max_frames: int | None = None,
    interrupt_event: Any = None,
) -> dict[str, Any]:
    suffix = validate_uploaded_file(uploaded_file, settings.video_formats, "video")
    output_name = f"{_safe_stem(_upload_name(uploaded_file), 'video')}_annotated.mp4"
    temp_path, owned_temp = _upload_source_path(uploaded_file, suffix)
    try:
        tracking = mode in {"Tracking", "Tracking + analytics"}
        analytics = mode == "Tracking + analytics"
        counting_line = None
        if analytics and counting_line_enabled:
            counting_line = CountingLine(
                (line_coordinates[0], line_coordinates[1]),
                (line_coordinates[2], line_coordinates[3]),
                in_side=in_side,
                name="dashboard_line",
            )
        result = process_video(
            temp_path,
            settings=settings,
            output_filename=output_name,
            tracking=tracking,
            analytics=analytics,
            counting_line=counting_line,
            progress_callback=progress_callback,
            start_frame=start_frame,
            max_frames=max_frames,
            interrupt_event=interrupt_event,
        )
        output_path = getattr(result, "output_path", None) or getattr(
            result, "annotated_video_path", None
        )
        browser_path = (
            getattr(result, "browser_video_path", None)
            or getattr(result, "converted_video_path", None)
            or getattr(result, "playback_video_path", None)
            or getattr(result, "h264_video_path", None)
        )
        if browser_path is not None and not Path(browser_path).exists():
            browser_path = None
        return {
            "result": result,
            "output_path": output_path,
            "browser_video_path": browser_path,
            "converted_video_path": browser_path,
            "playback_video_path": browser_path,
            "h264_video_path": browser_path,
        }
    finally:
        if owned_temp:
            _cleanup_path(temp_path)


def _dashboard_counting_line(
    mode: str,
    counting_line_enabled: bool,
    line_coordinates: tuple[int, int, int, int],
    in_side: int,
) -> CountingLine | None:
    if mode == "Tracking + analytics" and counting_line_enabled:
        return CountingLine(
            (line_coordinates[0], line_coordinates[1]),
            (line_coordinates[2], line_coordinates[3]),
            in_side=in_side,
            name="dashboard_line",
        )
    return None


def create_video_job(
    uploaded_file: Any,
    settings: Any,
    *,
    mode: str,
    counting_line_enabled: bool,
    line_coordinates: tuple[int, int, int, int],
    in_side: int = 1,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Create one chunked, interruptible video job and keep its temp upload."""
    suffix = validate_uploaded_file(uploaded_file, settings.video_formats, "video")
    output_name = f"{_safe_stem(_upload_name(uploaded_file), 'video')}_annotated.mp4"
    temp_path, owned_temp = _upload_source_path(uploaded_file, suffix)
    tracking = mode in {"Tracking", "Tracking + analytics"}
    analytics = mode == "Tracking + analytics"
    counting_line = _dashboard_counting_line(mode, counting_line_enabled, line_coordinates, in_side)
    try:
        session = VideoProcessingSession(
            temp_path,
            settings=settings,
            output_filename=output_name,
            tracking=tracking,
            analytics=analytics,
            counting_line=counting_line,
            start_frame=start_frame,
            max_frames=max_frames,
            keep_last_frame=True,
        )
    except Exception:
        if owned_temp:
            _cleanup_path(temp_path)
        raise
    return {
        "session": session,
        "temp_path": temp_path,
        "owned_temp": owned_temp,
        "stop_requested": False,
        "source_name": _upload_name(uploaded_file),
        "mode": mode,
    }


def finish_video_job(job: dict[str, Any], state_key: str) -> dict[str, Any]:
    """Finalize a job, clean its temp upload and build the dashboard output."""
    session = job["session"]
    try:
        result = session.finalize()
    finally:
        if job.get("owned_temp", True):
            _cleanup_path(job.get("temp_path"))
    output_path = getattr(result, "output_path", None) or getattr(
        result, "annotated_video_path", None
    )
    browser_path = (
        getattr(result, "browser_video_path", None)
        or getattr(result, "converted_video_path", None)
        or getattr(result, "playback_video_path", None)
        or getattr(result, "h264_video_path", None)
    )
    if browser_path is not None and not Path(browser_path).exists():
        browser_path = None
    return {
        "result": result,
        "output_path": output_path,
        "browser_video_path": browser_path,
        "converted_video_path": browser_path,
        "playback_video_path": browser_path,
        "h264_video_path": browser_path,
        "state_key": state_key,
        "source_name": job.get("source_name", ""),
        "mode": job.get("mode", ""),
    }


def discard_video_job(job: dict[str, Any]) -> None:
    """Release a job and remove its partial output and temp upload."""
    session = job.get("session")
    if session is not None:
        with contextlib.suppress(Exception):
            session.abort()
    if job.get("owned_temp", True):
        _cleanup_path(job.get("temp_path"))


def render_last_run_caption(output: dict[str, Any]) -> None:
    """Label dashboard results with the run that produced them."""
    result = output.get("result")
    if result is None:
        return
    source = str(output.get("source_name") or Path(getattr(result, "video_path", "") or "").name)
    mode = str(output.get("mode") or "")
    parts = [f"Most recent video run: {source or 'unknown source'}"]
    if mode:
        parts.append(mode)
    frames = getattr(result, "frames_processed", 0)
    start = getattr(result, "started_from_frame", 0)
    parts.append(f"{frames} frames from source frame {start}")
    if getattr(result, "interrupted", False):
        parts.append("interrupted (partial)")
    st.caption(" | ".join(parts))


def format_duration(seconds: float | None) -> str:
    """Format seconds as m:ss, or return a clear unavailable label."""
    if seconds is None:
        return "unavailable"
    total = max(0, int(round(float(seconds))))
    return f"{total // 60}:{total % 60:02d}"


def render_overview(settings: Any) -> None:
    render_header(
        "VisionTrack AI", "CPU-friendly detection, tracking, counting, and analytics dashboard"
    )
    st.markdown(
        "VisionTrack AI processes images and videos with RF-DETR Nano detection, "
        "ByteTrack tracking, object counting, directional line crossing, and evaluation "
        "reporting."
    )
    st.subheader("Capabilities")
    st.markdown(
        "- Image detection with bounding boxes and class counts\n"
        "- Detection-only, tracking, and tracking-plus-analytics video modes\n"
        "- Unique object counting and trajectories\n"
        "- Directional IN/OUT counting with a configurable virtual line\n"
        "- JSON, CSV, and Markdown evaluation reports"
    )
    st.subheader("Status")
    model_exists = Path(settings.model_path).is_file()
    target_summary = ", ".join(getattr(settings, "target_classes", ())) or "all classes"
    st.markdown(
        f"- Selected detector: **{getattr(settings, 'detector_backend', 'rf_detr')}**\n"
        f"- Device: **{getattr(settings, 'device', 'cpu')}**\n"
        f"- Detector checkpoint present: **{'yes' if model_exists else 'no'}**\n"
        f"- Target classes: **{target_summary}**"
    )
    last_video = st.session_state.get("video_output")
    last_result = last_video.get("result") if isinstance(last_video, dict) else None
    if last_result is not None:
        st.subheader("Last processing run")
        render_last_run_caption(last_video)
        render_metric_row(
            {
                "Frames processed": getattr(last_result, "frames_processed", 0),
                "Processing FPS": round(float(getattr(last_result, "processing_fps", 0.0)), 2),
                "Total detections": getattr(last_result, "total_detections", 0),
                "Peak active tracks": getattr(last_result, "max_active_tracks", 0),
                "IN": getattr(last_result, "in_count", 0),
                "OUT": getattr(last_result, "out_count", 0),
            }
        )
    st.subheader("Model and device")
    st.json(format_settings_summary(settings))
    st.subheader("First-time use")
    st.info(
        "Place `rf-detr-nano.pth` in the `models` directory before running detection. "
        "Uploaded files are processed locally and are not sent to an external service."
    )


def render_image_detection(settings: Any) -> None:
    st.markdown(
        "<style>div[data-testid='stVerticalBlock']{gap:0.4rem;} "
        ".stImage{margin-bottom:0.2rem;} "
        "div[style*='2147483647']{display:none !important;}</style>",
        unsafe_allow_html=True,
    )
    render_header("Image Detection", "Upload an image and run the RF-DETR Nano detector")
    upload_col, action_col = st.columns([4, 1])
    with upload_col:
        uploaded = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp", "tiff"], help=None
        )
    run_clicked = False
    with action_col:
        run_clicked = st.button("Run detection", type="primary")
    if uploaded is None:
        render_empty_state("Upload an image to begin detection.")
        return

    state_key = (
        f"{getattr(uploaded, 'name', '')}:{getattr(uploaded, 'size', 0)}"
        f":{getattr(settings, 'detector_backend', '')}"
        f":{getattr(settings, 'confidence_threshold', '')}"
        f":{getattr(settings, 'target_classes', ())}"
    )
    original = _read_uploaded_image(uploaded)
    if original is None:
        render_error("The uploaded image could not be decoded.")
        return
    original_rgb = _bgr_to_rgb(original)
    original_width = min(int(original_rgb.shape[1]), 320)
    original_left, original_center, original_right = st.columns([1, 2, 1])
    with original_center:
        st.image(original_rgb, caption="Original image", width=original_width)

    if run_clicked:
        try:
            with st.spinner("Running detection..."):
                output = run_image_detection(uploaded, settings)
            output["state_key"] = state_key
            st.session_state["image_output"] = output
            render_success("Detection completed.")
        except (ModelError, ProcessingError, ValidationError, FileHandlingError) as exc:
            render_error(str(exc))

    output = st.session_state.get("image_output")
    if not output or output.get("state_key") != state_key:
        return
    result = output["result"]
    annotated = output["annotated"]

    left_col, center_col, right_col = st.columns([1, 4, 1])
    with center_col:
        if annotated is not None:
            annotated_rgb = _bgr_to_rgb(annotated)
            annotated_width = min(int(annotated_rgb.shape[1]), 700)
            st.image(annotated_rgb, caption="Annotated image", width=annotated_width)

        metric_left, metric_right = st.columns(2)
        with metric_left:
            st.metric("Detections", result.total_detections)
        with metric_right:
            st.metric("Inference ms", round(float(result.inference_ms), 2))

        counts = _image_counts(result)
        if counts:
            st.subheader("Class counts")
            chart = build_count_chart(counts)
            if chart is not None:
                st.plotly_chart(chart, width=520)
        st.subheader("Detection details")
        render_detection_table(getattr(result, "detections", ()))

        annotated_path = output.get("annotated_path")
        if annotated_path is not None and Path(annotated_path).exists():
            with open(annotated_path, "rb") as handle:
                st.download_button(
                    "Download annotated image", handle.read(), file_name=Path(annotated_path).name
                )


def render_video_analytics(settings: Any) -> None:
    render_header(
        "Video Analytics", "Upload a video or pick a sample, then choose a processing mode"
    )
    uploaded = None
    source_mode = st.radio(
        "Video source",
        ["Upload video", "Sample recording"],
        horizontal=True,
        key="video_source_mode",
        help="Sample recordings are read from data/samples and are never modified.",
    )
    if source_mode == "Sample recording":
        samples = _sample_video_paths(settings)
        if not samples:
            render_empty_state("No sample recordings were found in data/samples.")
            return
        sample_names = [path.name for path in samples]
        selected_sample = st.selectbox("Sample recording", sample_names, key="sample_video_name")
        uploaded = LocalVideoFile(samples[sample_names.index(selected_sample)])
    else:
        uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if uploaded is None:
        render_empty_state("Upload a video to begin processing.")
        return

    mode = st.selectbox("Processing mode", ["Detection only", "Tracking", "Tracking + analytics"])
    counting_line_enabled = False
    line_coordinates = (0, 0, 0, 0)
    in_side = 1
    video_dimensions = _uploaded_video_dimensions(uploaded) if uploaded is not None else None
    if mode == "Tracking + analytics":
        counting_line_enabled = st.checkbox("Enable counting line", value=True)
        if counting_line_enabled:
            if video_dimensions is None:
                st.warning("Video dimensions could not be read. The counting line is disabled.")
                counting_line_enabled = False
            else:
                video_width, video_height = video_dimensions
                default_line = default_counting_line(video_width, video_height)
                widget_key = f"{uploaded.name}:{uploaded.size}"
                col1, col2, col3, col4 = st.columns(4)
                x1 = col1.number_input(
                    "Line x1", value=default_line[0], step=1, key=f"line_x1:{widget_key}"
                )
                y1 = col2.number_input(
                    "Line y1", value=default_line[1], step=1, key=f"line_y1:{widget_key}"
                )
                x2 = col3.number_input(
                    "Line x2", value=default_line[2], step=1, key=f"line_x2:{widget_key}"
                )
                y2 = col4.number_input(
                    "Line y2", value=default_line[3], step=1, key=f"line_y2:{widget_key}"
                )
                line_coordinates = (int(x1), int(y1), int(x2), int(y2))
                try:
                    line_coordinates = validate_counting_line(
                        line_coordinates, video_width, video_height
                    )
                except ValidationError as exc:
                    st.error(str(exc))
                    counting_line_enabled = False
                    line_coordinates = (0, 0, 0, 0)
                if counting_line_enabled:
                    direction_choice = st.selectbox(
                        "IN direction",
                        ["Top to bottom", "Bottom to top"],
                        help=(
                            "Direction that counts as IN. OUT is the opposite direction. "
                            "For the default horizontal line, top to bottom is the "
                            "normal traffic direction in the image."
                        ),
                        key=f"line_direction:{widget_key}",
                    )
                    in_side = 1 if direction_choice == "Top to bottom" else -1

    segment_col1, segment_col2 = st.columns(2)
    start_frame = int(
        segment_col1.number_input(
            "Start frame",
            min_value=0,
            value=0,
            step=1,
            help="Skip leading frames. Combine with Maximum frames to process a segment.",
            key=f"start_frame:{uploaded.name}:{uploaded.size}",
        )
    )
    max_frames_input = int(
        segment_col2.number_input(
            "Maximum frames (0 = full video)",
            min_value=0,
            value=0,
            step=10,
            help="Process only this many frames from the start frame.",
            key=f"max_frames:{uploaded.name}:{uploaded.size}",
        )
    )
    max_frames = None if max_frames_input == 0 else max_frames_input

    state_key = (
        f"{getattr(uploaded, 'name', '')}:{getattr(uploaded, 'size', 0)}:{mode}"
        f":{getattr(settings, 'detector_backend', '')}"
        f":{getattr(settings, 'confidence_threshold', '')}"
        f":{getattr(settings, 'target_classes', ())}"
        f":{getattr(getattr(settings, 'tracking', None), 'track_buffer', '')}"
        f":{counting_line_enabled}:{in_side}:{line_coordinates}"
        f":{start_frame}:{max_frames}"
    )

    job = st.session_state.get("video_job")
    if job is not None and job.get("state_key") != state_key:
        discard_video_job(job)
        st.session_state.pop("video_job", None)
        job = None
        st.info("Inputs changed. The running job was stopped and its partial output was removed.")

    start_col, stop_col = st.columns([1, 1])
    start_clicked = start_col.button(
        "Process video",
        type="primary",
        disabled=job is not None,
        key=f"process_btn:{state_key}",
    )
    stop_clicked = stop_col.button(
        "Stop processing",
        disabled=job is None,
        key=f"stop_btn:{state_key}",
    )

    if start_clicked:
        if job is not None:
            st.warning("A video job is already running. Stop it before starting another.")
        else:
            try:
                job = create_video_job(
                    uploaded,
                    settings,
                    mode=mode,
                    counting_line_enabled=counting_line_enabled,
                    line_coordinates=line_coordinates,
                    in_side=in_side,
                    start_frame=start_frame,
                    max_frames=max_frames,
                )
                job["state_key"] = state_key
                st.session_state["video_job"] = job
            except (
                ModelError,
                ProcessingError,
                ValidationError,
                FileHandlingError,
                VisionTrackError,
            ) as exc:
                render_error(str(exc))
                job = None

    if job is not None:
        session = job["session"]
        if stop_clicked:
            job["stop_requested"] = True
            session.stop()

        done = session.frames_processed
        total = session.planned_total
        fraction = (done / total) if total else min(done / 100.0, 1.0)
        st.progress(min(max(float(fraction), 0.0), 1.0))
        status_cols = st.columns(4)
        current_frame = session.last_frame_index
        status_cols[0].caption(
            f"Current frame: {current_frame if current_frame is not None else 'not started'}"
        )
        status_cols[1].caption(f"Frames processed: {done}" + (f" / {total}" if total else ""))
        status_cols[2].caption(f"Elapsed: {format_duration(session.elapsed_seconds)}")
        status_cols[3].caption(
            f"Estimated remaining: {format_duration(session.estimated_remaining_seconds())}"
        )
        if session.last_annotated_frame is not None:
            st.image(
                _bgr_to_rgb(session.last_annotated_frame),
                caption=f"Latest annotated frame {current_frame}",
                width=480,
            )

        error: Exception | None = None
        more: bool | None = None
        if job["stop_requested"]:
            more = False
        else:
            try:
                more = session.step(max_frames=4, time_budget_seconds=2.0)
            except (
                ModelError,
                ProcessingError,
                ValidationError,
                FileHandlingError,
                VisionTrackError,
            ) as exc:
                error = exc

        if error is None and more is True:
            st.rerun()
        elif error is None:
            try:
                output = finish_video_job(job, state_key)
            except (
                ModelError,
                ProcessingError,
                ValidationError,
                FileHandlingError,
                VisionTrackError,
            ) as exc:
                error = exc
            else:
                st.session_state.pop("video_job", None)
                output["notice"] = "stopped" if output["result"].interrupted else "completed"
                st.session_state["video_output"] = output
                st.rerun()
        if error is not None:
            discard_video_job(job)
            st.session_state.pop("video_job", None)
            render_error(str(error))

    output = st.session_state.get("video_output")
    if not output or output.get("state_key") != state_key:
        return
    result = output["result"]
    notice = output.get("notice")
    if notice == "stopped" or getattr(result, "interrupted", False):
        st.warning(
            f"Processing stopped after {getattr(result, 'frames_processed', 0)} frames. "
            "The partial video and results are preserved."
        )
    elif notice == "completed":
        render_success("Video processing completed.")
    output_path = output.get("output_path")
    result = output.get("result")
    playback_path = (
        output.get("browser_video_path")
        or output.get("converted_video_path")
        or output.get("playback_video_path")
        or output.get("h264_video_path")
        or (getattr(result, "browser_video_path", None) if result is not None else None)
        or (getattr(result, "converted_video_path", None) if result is not None else None)
        or (getattr(result, "playback_video_path", None) if result is not None else None)
        or (getattr(result, "h264_video_path", None) if result is not None else None)
        or output_path
    )
    if playback_path is not None and Path(playback_path).exists():
        st.video(str(playback_path))
    if output_path is not None and Path(output_path).exists():
        with open(output_path, "rb") as handle:
            st.download_button(
                "Download processed video", handle.read(), file_name=Path(output_path).name
            )

    metadata = getattr(result, "metadata", None)
    if metadata is not None:
        st.caption(
            f"Source: {Path(getattr(result, 'video_path', '') or '').name} | "
            f"{getattr(metadata, 'width', 0)}x{getattr(metadata, 'height', 0)} | "
            f"{round(float(getattr(metadata, 'fps', 0.0)), 2)} FPS | "
            f"{getattr(metadata, 'frame_count', 0)} frames | "
            f"{round(float(getattr(metadata, 'duration_seconds', 0.0)), 1)} s"
        )
    render_metric_row(
        {
            "Frames processed": getattr(result, "frames_processed", 0),
            "Total detections": getattr(result, "total_detections", 0),
            "Unique tracks": getattr(result, "unique_tracks", 0),
            "Peak active tracks": getattr(result, "max_active_tracks", 0),
            "Processing seconds": round(float(getattr(result, "processing_seconds", 0.0)), 2),
            "Processing FPS": round(float(getattr(result, "processing_fps", 0.0)), 2),
        }
    )
    st.caption(f"Frames with no detections: {getattr(result, 'empty_detection_frames', 0)}")

    counts = _video_counts(result)
    if counts:
        st.subheader("Unique counts")
        chart = build_count_chart(counts)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
    directional = getattr(result, "directional_counts", None)
    if isinstance(directional, dict) and directional:
        st.subheader("Directional counts")
        chart = build_directional_chart(directional)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)

    events = getattr(result, "crossing_events", None) or []
    summary = summarize_video_result(result)
    export_json, export_markdown, export_csv = st.columns(3)
    with export_json:
        st.download_button(
            "Download summary JSON",
            json.dumps(summary, indent=2, default=str),
            file_name="video_summary.json",
            mime="application/json",
            key=f"summary_json:{state_key}",
        )
    with export_markdown:
        st.download_button(
            "Download summary Markdown",
            video_summary_markdown(summary),
            file_name="video_summary.md",
            mime="text/markdown",
            key=f"summary_md:{state_key}",
        )
    with export_csv:
        if events:
            st.download_button(
                "Download crossing events CSV",
                crossing_events_csv(events),
                file_name="crossing_events.csv",
                mime="text/csv",
                key=f"events_csv:{state_key}",
            )

    if mode == "Tracking + analytics" and getattr(result, "analytics_result", None) is not None:
        analytics = result.analytics_result
        st.subheader("Analytics summary")
        st.json(analytics.to_dict() if hasattr(analytics, "to_dict") else dict(analytics))


def render_tracking_and_counting(settings: Any) -> None:
    render_header("Tracking and Object Counting", "Review unique object counts and trajectories")
    output = st.session_state.get("video_output")
    if not output:
        render_empty_state("Process a video in Tracking or Tracking + analytics mode first.")
        return
    result = output["result"]
    render_last_run_caption(output)
    render_metric_row(
        {
            "Unique objects": getattr(result, "unique_tracks", 0),
            "IN": getattr(result, "in_count", 0),
            "OUT": getattr(result, "out_count", 0),
            "Total crossings": getattr(result, "total_crossings", 0),
        }
    )
    counts = _video_counts(result)
    if counts:
        st.subheader("Unique object counts")
        chart = build_count_chart(counts)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
        st.dataframe(
            [{"class": key, "unique_count": value} for key, value in counts.items()],
            use_container_width=True,
        )
    else:
        render_empty_state("No tracked objects are available.")

    directional = getattr(result, "directional_counts", None)
    if isinstance(directional, dict) and directional:
        st.subheader("Directional IN/OUT counts by class")
        chart = build_directional_chart(directional)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
        st.dataframe(
            [
                {
                    "class": label,
                    "in": int((values or {}).get("in", 0)),
                    "out": int((values or {}).get("out", 0)),
                    "total": int((values or {}).get("total", 0)),
                }
                for label, values in directional.items()
            ],
            use_container_width=True,
        )

    events = getattr(result, "crossing_events", None) or []
    if events:
        st.subheader("Crossing event history")
        timeline = build_crossing_timeline(events)
        if timeline is not None:
            st.plotly_chart(timeline, use_container_width=True)
        st.dataframe(
            [
                {
                    "event": event.get("event_id"),
                    "video": event.get("video"),
                    "frame": event.get("source_frame"),
                    "time_s": event.get("timestamp_seconds"),
                    "track": event.get("track_id"),
                    "class": event.get("label"),
                    "direction": event.get("direction"),
                    "confidence": event.get("confidence"),
                    "line": (
                        f"({(event.get('line') or {}).get('start', ['?', '?'])[0]}, "
                        f"{(event.get('line') or {}).get('start', ['?', '?'])[1]}) -> "
                        f"({(event.get('line') or {}).get('end', ['?', '?'])[0]}, "
                        f"{(event.get('line') or {}).get('end', ['?', '?'])[1]})"
                    ),
                }
                for event in events
            ],
            use_container_width=True,
        )
        st.download_button(
            "Download crossing events CSV",
            crossing_events_csv(events),
            file_name="crossing_events.csv",
            mime="text/csv",
            key=f"tracking_events_csv:{id(result)}:{len(events)}",
        )
    else:
        st.caption("No line-crossing events were recorded for this run.")

    trajectories = getattr(result, "trajectories", None)
    if isinstance(trajectories, dict) and trajectories:
        st.subheader("Trajectory point counts")
        trajectory_counts = {str(key): len(value) for key, value in trajectories.items()}
        chart = build_count_chart(trajectory_counts, title="Trajectory point counts")
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)

    st.caption("Unique tracked objects are not the same as per-frame detections.")


def render_analytics(settings: Any) -> None:
    render_header("Analytics", "Charts and processing statistics")
    output = st.session_state.get("video_output") or st.session_state.get("image_output")
    if not output:
        render_empty_state("Run image detection or video processing to see analytics.")
        return
    if "result" in output and hasattr(output["result"], "processing_fps"):
        result = output["result"]
        render_last_run_caption(output)
        metrics = {
            "frames_processed": getattr(result, "frames_processed", 0),
            "total_detections": getattr(result, "total_detections", 0),
            "processing_fps": round(float(getattr(result, "processing_fps", 0.0)), 2),
        }
        chart = build_processing_chart(metrics)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
    counts = _video_counts(output.get("result")) if "result" in output else {}
    if not counts and "result" in output:
        counts = _image_counts(output["result"])
    if counts:
        chart = build_count_chart(counts)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
    directional = getattr(output.get("result"), "directional_counts", None)
    if isinstance(directional, dict) and directional:
        chart = build_directional_chart(directional)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)
    events = getattr(output.get("result"), "crossing_events", None) or []
    if events:
        timeline = build_crossing_timeline(events)
        if timeline is not None:
            st.plotly_chart(timeline, use_container_width=True)
    if not counts and not directional and not events:
        render_empty_state("No analytics data is available for this result.")


def _list_report_files(settings: Any) -> list[Path]:
    directories = [settings.evaluation_dir, settings.report_output_dir]
    files: list[Path] = []
    for directory in directories:
        if directory.exists():
            for path in directory.rglob("*"):
                if path.name.startswith(("_", ".")):
                    continue
                if path.is_file() and path.suffix.lower() in {".json", ".csv", ".md", ".markdown"}:
                    files.append(path)
    unique = sorted(set(files), key=lambda item: item.stat().st_mtime, reverse=True)
    return unique[:200]


def render_evaluation(settings: Any) -> None:
    render_header("Evaluation and Benchmarks", "View available reports and benchmark metadata")
    st.warning(
        "Precision, Recall, F1, AP, mAP, MOTA, MOTP, and IDF1 require appropriate labelled "
        "ground-truth data. Missing metrics are not treated as zero."
    )

    report_files = _list_report_files(settings)
    if not report_files:
        render_empty_state("No evaluation reports are available yet.")
    else:
        report_options = {}
        for path in report_files:
            try:
                label = str(path.relative_to(settings.project_root))
            except ValueError:
                label = str(path)
            report_options[label] = path
        selected = st.selectbox("Available report", list(report_options))
        path = report_options[selected]
        if path.suffix.lower() == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                st.json(payload)
                if isinstance(payload, dict):
                    benchmarks = payload.get("benchmarks", [])
                    if benchmarks:
                        st.subheader("Benchmark timings")
                        for benchmark in benchmarks:
                            st.json(benchmark)
                    environment = payload.get("environment")
                    if environment:
                        st.subheader("Environment")
                        st.json(environment)
            except (OSError, json.JSONDecodeError) as exc:
                render_error(f"Could not read report: {exc}")
        elif path.suffix.lower() in {".md", ".markdown"}:
            try:
                st.markdown(path.read_text(encoding="utf-8"))
            except OSError as exc:
                render_error(f"Could not read report: {exc}")
        else:
            try:
                import pandas as pd

                try:
                    dataframe = pd.read_csv(path)
                    st.dataframe(dataframe, use_container_width=True)
                except Exception:
                    st.code(path.read_text(encoding="utf-8"), language="text")
            except OSError as exc:
                render_error(f"Could not read report: {exc}")

    if st.button("Run model loading benchmark"):
        try:
            from src.evaluation.benchmarks import benchmark_model_loading

            with st.spinner("Benchmarking model loading..."):
                result = benchmark_model_loading(settings, warmup=0, repeats=1)
            st.json(result.to_dict())
        except Exception as exc:  # pragma: no cover - runtime guard
            render_error(str(exc))

    st.caption("Synthetic test results are not real-world accuracy results.")


def render_live_rtsp(settings: Any) -> None:
    render_header("Live RTSP Camera", "Process a live RTSP stream like a CCTV camera.")
    from src.processing.rtsp import RTSPConnection, validate_rtsp_url

    if "rtsp_conn" not in st.session_state:
        st.session_state["rtsp_conn"] = None
    url = st.text_input("RTSP URL", value="rtsp://127.0.0.1:8554/traffic", key="rtsp_url")
    col1, col2 = st.columns(2)
    if col1.button("Connect", key="rtsp_connect"):
        if not validate_rtsp_url(url):
            st.error("Invalid RTSP URL.")
        else:
            conn = RTSPConnection(url=url)
            if conn.connect(timeout_seconds=5.0):
                st.session_state["rtsp_conn"] = conn
                st.success("Connected.")
            else:
                st.error(conn.last_error or "Connection failed.")
    if col2.button("Disconnect", key="rtsp_disconnect"):
        if st.session_state["rtsp_conn"] is not None:
            st.session_state["rtsp_conn"].disconnect()
        st.session_state["rtsp_conn"] = None
        st.info("Disconnected.")
    conn = st.session_state.get("rtsp_conn")
    if conn is None or not conn.is_connected:
        render_empty_state("Not connected.")
        return
    st.write(f"Connected: {conn.url} | Frames received: {conn.frames_received}")
    frame = conn.read_frame()
    if frame is None:
        st.warning(conn.last_error or "No frame.")
        return
    st.image(_bgr_to_rgb(frame), use_container_width=True)


def _autonomous_annotation_root(settings: Any) -> Path:
    return (
        settings.project_root
        / "evaluation"
        / "real_world_production"
        / "accuracy_validation"
        / "annotation"
    )


def render_model_comparison(settings: Any) -> None:
    render_header("Model Comparison", "RF-DETR Nano and RT-DETRv2 agreement, counts and runtime")
    root = _autonomous_annotation_root(settings)
    ai_files = sorted((root / "ai_pseudo_labels").glob("*_ai_pseudo_labels.json"))
    rows = []
    for ai_path in ai_files:
        stem = ai_path.name.replace("_ai_pseudo_labels.json", "")
        rt_path = root / "rtdetr_pseudo_labels" / f"{stem}_rtdetr_pseudo_labels.json"
        ai_payload = json.loads(ai_path.read_text(encoding="utf-8"))
        if rt_path.exists():
            rt_payload = json.loads(rt_path.read_text(encoding="utf-8"))
        else:
            rt_payload = {"frames": []}
        ai_count = sum(len(f.get("annotations", [])) for f in ai_payload.get("frames", []))
        rt_count = sum(len(f.get("annotations", [])) for f in rt_payload.get("frames", []))
        rows.append(
            {
                "video": ai_payload.get("video", stem),
                "rf_detr_detections": ai_count,
                "rtdetr_detections": rt_count,
            }
        )
    if rows:
        import pandas as pd

        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        render_empty_state("No model prediction files are available.")
    st.caption("AI pseudo-label counts and agreement statistics, not verified accuracy.")


def render_autonomous_annotation_results(settings: Any) -> None:
    render_header("Autonomous Annotation Results", "AI-only consensus annotations and uncertainty")
    root = _autonomous_annotation_root(settings)
    summary_path = root / "autonomous" / "autonomous_summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        st.json(payload)
    else:
        render_empty_state("Run scripts/run_autonomous_annotation.py first.")
    proposal_files = sorted((root / "autonomous").glob("*_proposals.json"))
    total = 0
    categories: dict[str, int] = {}
    for path in proposal_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for proposal in payload.get("proposals", []):
            total += 1
            category = proposal.get("consensus_category") or proposal.get("provenance") or "unknown"
            categories[category] = categories.get(category, 0) + 1
    st.metric("Proposal records", total)
    if categories:
        import pandas as pd

        rows = [{"category": k, "count": v} for k, v in sorted(categories.items())]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption("AI consensus and pseudo-labels are not independent human-verified ground truth.")


def render_export_centre(settings: Any) -> None:
    render_header("Export Centre", "Download reports and generated annotation files")
    report_files = _list_report_files(settings)
    if report_files:
        for path in report_files:
            st.download_button(
                label=f"Download {path.name}",
                data=path.read_bytes(),
                file_name=path.name,
                key=f"export_{path}",
            )
    else:
        render_empty_state("No report files are available yet.")
    root = _autonomous_annotation_root(settings)
    for path in sorted(root.glob("**/*.json")):
        if path.is_file():
            st.caption(str(path.relative_to(settings.project_root)))


def main() -> None:
    st.set_page_config(page_title="VisionTrack AI", page_icon=":movie_camera:", layout="wide")
    try:
        settings = load_dashboard_settings()
    except VisionTrackError as exc:
        st.error(f"Configuration error: {exc}")
        return

    preset_names = list(PRESETS.keys())
    preset_name = st.sidebar.selectbox(
        "Performance preset",
        preset_names,
        index=preset_names.index("balanced"),
        help=(
            "Accuracy uses a lower confidence threshold and a longer track buffer. "
            "Speed uses a higher threshold and a shorter track buffer. "
            "No preset changes the model or drops classes."
        ),
    )
    settings = apply_preset(settings, preset_name)

    target_classes = st.sidebar.multiselect(
        "Target classes (road users)",
        options=ROAD_USER_CLASSES,
        default=ROAD_USER_CLASSES,
        help=(
            "Only these classes are kept. Use this to drop non-road false positives "
            "such as browser interface elements. Clear the selection to keep all classes."
        ),
    )
    settings = replace(settings, target_classes=tuple(target_classes))

    detector_options = ["RF-DETR Nano (default)"]
    if Path(settings.rtdetr_model_dir).is_dir():
        detector_options.append("RT-DETRv2 R18 (optional)")
    else:
        st.sidebar.caption("RT-DETRv2 is unavailable because its checkpoint directory is missing.")
    detector_choice = st.sidebar.selectbox("Detector", detector_options)
    selected_threshold = (
        settings.rtdetr_confidence_threshold
        if detector_choice.startswith("RT-DETRv2")
        else settings.confidence_threshold
    )
    confidence_threshold = st.sidebar.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(selected_threshold),
        step=0.05,
        help="Lower values keep more detections. Higher values reduce false positives.",
    )
    try:
        settings = apply_dashboard_overrides(
            settings,
            detector_choice=detector_choice,
            confidence_threshold=confidence_threshold,
        )
    except ValidationError as exc:
        st.sidebar.error(str(exc))

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Image Detection",
            "Video Detection",
            "Tracking and Counting",
            "Analytics",
            "Live RTSP Camera",
            "Model Comparison",
            "Autonomous Annotation Results",
            "Evaluation and Performance Reports",
            "Export Centre",
        ],
    )

    if page == "Overview":
        render_overview(settings)
    elif page == "Image Detection":
        render_image_detection(settings)
    elif page == "Video Detection":
        render_video_analytics(settings)
    elif page == "Tracking and Counting":
        render_tracking_and_counting(settings)
    elif page == "Analytics":
        render_analytics(settings)
    elif page == "Live RTSP Camera":
        render_live_rtsp(settings)
    elif page == "Model Comparison":
        render_model_comparison(settings)
    elif page == "Autonomous Annotation Results":
        render_autonomous_annotation_results(settings)
    elif page == "Export Centre":
        render_export_centre(settings)
    else:
        render_evaluation(settings)


if __name__ == "__main__":
    main()
