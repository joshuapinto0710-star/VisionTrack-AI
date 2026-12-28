"""VisionTrack AI Streamlit dashboard."""

from __future__ import annotations

import contextlib
import json
import tempfile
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
    build_directional_chart,
    build_processing_chart,
)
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
from src.processing.video_processor import get_video_metadata, process_video


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(validate_frame(image), cv2.COLOR_BGR2RGB)


def _read_uploaded_image(uploaded_file: Any) -> np.ndarray | None:
    data = uploaded_file.getvalue()
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return image


def _save_upload_to_temp(uploaded_file: Any, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded_file.getvalue())
        return Path(handle.name)


def _cleanup_path(path: str | Path | None) -> None:
    if path is None:
        return
    with contextlib.suppress(OSError):
        Path(path).unlink(missing_ok=True)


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


def _uploaded_video_dimensions(uploaded_file: Any) -> tuple[int, int] | None:
    """Read width and height from an uploaded video without processing it."""
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temp_path = _save_upload_to_temp(uploaded_file, suffix)
    try:
        metadata = get_video_metadata(temp_path)
    except (OSError, ProcessingError, ValidationError, FileHandlingError, ValueError):
        return None
    finally:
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


def run_image_detection(uploaded_file: Any, settings: Any) -> dict[str, Any]:
    suffix = Path(uploaded_file.name).suffix.lower() or ".png"
    temp_path = _save_upload_to_temp(uploaded_file, suffix)
    try:
        result = process_image(temp_path, settings=settings)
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
) -> dict[str, Any]:
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temp_path = _save_upload_to_temp(uploaded_file, suffix)
    try:
        tracking = mode in {"Tracking", "Tracking + analytics"}
        analytics = mode == "Tracking + analytics"
        counting_line = line_coordinates if (analytics and counting_line_enabled) else None
        result = process_video(
            temp_path,
            settings=settings,
            tracking=tracking,
            analytics=analytics,
            counting_line=counting_line,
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
        _cleanup_path(temp_path)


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
            st.session_state["image_output"] = output
            render_success("Detection completed.")
        except (ModelError, ProcessingError, ValidationError, FileHandlingError) as exc:
            render_error(str(exc))

    output = st.session_state.get("image_output")
    if not output:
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
    render_header("Video Analytics", "Upload a video and choose a processing mode")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if uploaded is None:
        render_empty_state("Upload a video to begin processing.")
        return

    mode = st.selectbox("Processing mode", ["Detection only", "Tracking", "Tracking + analytics"])
    counting_line_enabled = False
    line_coordinates = (0, 0, 0, 0)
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

    if st.button("Process video", type="primary"):
        try:
            with st.spinner("Processing video..."):
                output = run_video_processing(
                    uploaded,
                    settings,
                    mode=mode,
                    counting_line_enabled=counting_line_enabled,
                    line_coordinates=line_coordinates,
                )
            st.session_state["video_output"] = output
            render_success("Video processing completed.")
        except (
            ModelError,
            ProcessingError,
            ValidationError,
            FileHandlingError,
            VisionTrackError,
        ) as exc:
            render_error(str(exc))

    output = st.session_state.get("video_output")
    if not output:
        return
    result = output["result"]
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

    render_metric_row(
        {
            "Frames processed": getattr(result, "frames_processed", 0),
            "Total detections": getattr(result, "total_detections", 0),
            "Unique tracks": getattr(result, "unique_tracks", 0),
            "Processing seconds": round(float(getattr(result, "processing_seconds", 0.0)), 2),
            "Processing FPS": round(float(getattr(result, "processing_fps", 0.0)), 2),
        }
    )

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
        st.subheader("Directional IN/OUT counts")
        chart = build_directional_chart(directional)
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)

    trajectories = getattr(result, "trajectories", None)
    if isinstance(trajectories, dict) and trajectories:
        st.subheader("Trajectory point counts")
        trajectory_counts = {str(key): len(value) for key, value in trajectories.items()}
        chart = build_count_chart(trajectory_counts)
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
    else:
        render_empty_state("No analytics data is available for this result.")


def _list_report_files(settings: Any) -> list[Path]:
    directories = [settings.evaluation_dir, settings.report_output_dir]
    files: list[Path] = []
    for directory in directories:
        if directory.exists():
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".json", ".csv", ".md", ".markdown"}:
                    files.append(path)
    return sorted(set(files))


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
        selected = st.selectbox("Available report", [str(path) for path in report_files])
        path = Path(selected)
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


def main() -> None:
    st.set_page_config(page_title="VisionTrack AI", page_icon=":movie_camera:", layout="wide")
    try:
        settings = load_dashboard_settings()
    except VisionTrackError as exc:
        st.error(f"Configuration error: {exc}")
        return

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Image Detection",
            "Video Analytics",
            "Tracking and Counting",
            "Analytics",
            "Evaluation and Benchmarks",
        ],
    )

    if page == "Overview":
        render_overview(settings)
    elif page == "Image Detection":
        render_image_detection(settings)
    elif page == "Video Analytics":
        render_video_analytics(settings)
    elif page == "Tracking and Counting":
        render_tracking_and_counting(settings)
    elif page == "Analytics":
        render_analytics(settings)
    else:
        render_evaluation(settings)


if __name__ == "__main__":
    main()
