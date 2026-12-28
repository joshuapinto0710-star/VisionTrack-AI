"""Video input validation and frame-by-frame processing.

The pipeline reuses the existing RF-DETR detector and annotation helpers. Videos
are read and written with OpenCV one frame at a time so the whole file is never
loaded into memory.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from config.settings import Settings, load_settings
from src.analytics.counter import ObjectCounter
from src.analytics.statistics import VideoAnalytics, build_video_analytics
from src.detection.detector import DetectionResult, Detector
from src.detection.preprocessing import validate_frame
from src.exceptions import (
    ConfigurationError,
    FileHandlingError,
    ProcessingError,
    ValidationError,
)
from src.file_utils import safe_output_path, validate_input_file
from src.logging_utils import get_logger
from src.processing.image_processor import annotate_image, get_detector
from src.tracking.tracker import Tracker, annotate_tracked_frame

logger = get_logger("processing.video_processor")

_SUPPORTED_VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata read from a video container."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float

    @property
    def frame_rate(self) -> float:
        """Alias for ``fps``."""
        return self.fps


@dataclass(frozen=True)
class VideoProcessingResult:
    """Result of processing one video file."""

    video_path: Path | None = None
    output_path: Path | None = None
    annotated_video_path: Path | None = None
    browser_video_path: Path | None = None
    converted_video_path: Path | None = None
    playback_video_path: Path | None = None
    h264_video_path: Path | None = None
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    duration_seconds: float = 0.0
    frames_processed: int = 0
    total_detections: int = 0
    average_inference_ms: float = 0.0
    processing_seconds: float = 0.0
    processing_fps: float = 0.0
    tracking_enabled: bool = False
    unique_tracks: int = 0
    analytics_enabled: bool = False
    analytics: Any = None
    analytics_result: Any = None
    counting_result: Any = None
    unique_counts: dict[str, int] = field(default_factory=dict)
    counts_by_class: dict[str, int] = field(default_factory=dict)
    total_crossings: int = 0
    in_count: int = 0
    out_count: int = 0
    directional_counts: dict[str, Any] = field(default_factory=dict)
    trajectories: dict[str, Any] = field(default_factory=dict)
    metadata: VideoMetadata | None = None

    def __post_init__(self) -> None:
        if self.output_path is None and self.annotated_video_path is not None:
            object.__setattr__(self, "output_path", self.annotated_video_path)
        if self.annotated_video_path is None and self.output_path is not None:
            object.__setattr__(self, "annotated_video_path", self.output_path)

    @property
    def output_video_path(self) -> Path | None:
        """Alias for ``output_path``."""
        return self.output_path

    @property
    def saved_video_path(self) -> Path | None:
        """Alias for ``output_path``."""
        return self.output_path

    @property
    def frame_count(self) -> int:
        """Alias for ``total_frames``."""
        return self.total_frames

    @property
    def processing_duration(self) -> float:
        """Alias for ``processing_seconds``."""
        return self.processing_seconds

    @property
    def processing_duration_seconds(self) -> float:
        """Alias for ``processing_seconds``."""
        return self.processing_seconds

    @property
    def effective_processing_fps(self) -> float:
        """Alias for ``processing_fps``."""
        return self.processing_fps

    @property
    def effective_fps(self) -> float:
        """Alias for ``processing_fps``."""
        return self.processing_fps

    @property
    def average_inference_time_ms(self) -> float:
        """Alias for ``average_inference_ms``."""
        return self.average_inference_ms

    @property
    def avg_inference_ms(self) -> float:
        """Alias for ``average_inference_ms``."""
        return self.average_inference_ms

    @property
    def duration(self) -> float:
        """Alias for ``duration_seconds``."""
        return self.duration_seconds

    @property
    def total_tracks(self) -> int:
        """Alias for ``unique_tracks``."""
        return self.unique_tracks

    @property
    def track_count(self) -> int:
        """Alias for ``unique_tracks``."""
        return self.unique_tracks

    @property
    def analytics_summary(self) -> Any:
        """Alias for ``analytics_result``."""
        return self.analytics_result if self.analytics_result is not None else self.analytics

    @property
    def unique_counts_by_class(self) -> dict[str, int]:
        return self.unique_counts or self.counts_by_class

    @property
    def class_counts(self) -> dict[str, int]:
        return self.counts_by_class or self.unique_counts

    @property
    def total_unique_tracks(self) -> int:
        if self.analytics_result is not None and hasattr(self.analytics_result, "total_unique"):
            return int(self.analytics_result.total_unique)
        return self.unique_tracks

    @property
    def total_unique_objects(self) -> int:
        return self.total_unique_tracks

    @property
    def crossings(self) -> int:
        return self.total_crossings

    @property
    def total_line_crossings(self) -> int:
        return self.total_crossings

    @property
    def total_in(self) -> int:
        return self.in_count

    @property
    def total_out(self) -> int:
        return self.out_count


def validate_video_file(path: str | Path, settings: Settings | None = None) -> Path:
    """Validate a video input path against the configured video formats."""
    active = settings or load_settings()
    return validate_input_file(path, active.video_formats, kind="video")


def _video_fourcc(output_path: Path) -> int:
    """Choose an OpenCV fourcc code for the output container."""
    suffix = output_path.suffix.lower()
    if suffix == ".avi":
        return cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter_fourcc(*"mp4v")


def _convert_video_to_h264(output_path: Path) -> bool:
    """Best-effort conversion of an MP4 to browser-friendly H.264.

    Returns True when the original file was replaced successfully. Missing
    FFmpeg or any conversion failure leaves the original file untouched.
    """
    if output_path is None or not Path(output_path).exists():
        return False
    if Path(output_path).suffix.lower() != ".mp4":
        return False
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    converted_path = Path(output_path).with_name(Path(output_path).stem + "_h264.mp4")
    temporary_path = Path(output_path).with_name(Path(output_path).stem + ".h264.tmp.mp4")
    try:
        with contextlib.suppress(OSError):
            temporary_path.unlink(missing_ok=True)
            converted_path.unlink(missing_ok=True)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(output_path),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(temporary_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=600,
        )
        if not temporary_path.exists() or temporary_path.stat().st_size <= 0:
            raise RuntimeError("FFmpeg produced an empty output")
        temporary_path.replace(converted_path)
        return True
    except Exception:
        with contextlib.suppress(OSError):
            temporary_path.unlink(missing_ok=True)
            converted_path.unlink(missing_ok=True)
        return False


def _read_metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    """Read metadata from an opened video capture."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 0:
        frame_count = 0
    duration_seconds = frame_count / fps if fps > 0 else 0.0
    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration_seconds,
    )


def get_video_metadata(
    video_path: str | Path,
    settings: Settings | None = None,
) -> VideoMetadata:
    """Open a video, read its metadata, and close it again."""
    source = validate_video_file(video_path, settings)
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ProcessingError(f"Cannot open video file: {source}")
        return _read_metadata(capture)
    finally:
        capture.release()


# Common aliases for callers and tests.
extract_video_metadata = get_video_metadata
read_video_metadata = get_video_metadata


def process_video(
    video_path: str | Path,
    settings: Settings | None = None,
    *,
    detector: Detector | None = None,
    output_filename: str | None = None,
    tracking: bool = False,
    track: bool | None = None,
    tracker: Tracker | None = None,
    analytics: bool = False,
    counting: bool = False,
    analyze: bool = False,
    enable_analytics: bool = False,
    enable_counting: bool = False,
    counter: ObjectCounter | None = None,
    analytics_counter: ObjectCounter | None = None,
    object_counter: ObjectCounter | None = None,
    counting_line: Any = None,
    virtual_line: Any = None,
    line: Any = None,
    trajectory_limit: int | None = None,
    max_trajectory_points: int | None = None,
    analytics_export_path: str | Path | None = None,
    export_path: str | Path | None = None,
) -> VideoProcessingResult:
    """Process a video frame by frame and save an annotated copy.

    The video is never loaded into memory in full. Frames are read, detected,
    annotated, and written one at a time. Pass a shared ``detector`` when
    processing several videos to avoid loading the model again.
    """
    if detector is not None and settings is not None and settings != detector.settings:
        raise ConfigurationError("settings and detector must use the same configuration")
    if tracker is not None and settings is not None and settings != tracker.settings:
        raise ConfigurationError("settings and tracker must use the same configuration")
    if tracker is not None and detector is not None and detector.settings != tracker.settings:
        raise ConfigurationError("detector and tracker must use the same configuration")

    active = detector.settings if detector is not None else (settings or load_settings())
    if tracker is not None and settings is not None and settings != tracker.settings:
        raise ConfigurationError("settings and tracker must use the same configuration")
    if tracker is not None and detector is not None and detector.settings != tracker.settings:
        raise ConfigurationError("detector and tracker must use the same configuration")

    active_counter = counter or analytics_counter or object_counter
    analytics_enabled = (
        analytics
        or counting
        or analyze
        or enable_analytics
        or enable_counting
        or active_counter is not None
        or counting_line is not None
        or virtual_line is not None
        or line is not None
        or analytics_export_path is not None
        or export_path is not None
    )
    tracking_enabled = tracker is not None or tracking or (track is True) or analytics_enabled
    source = validate_video_file(video_path, active)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ProcessingError(f"Cannot open video file: {source}")

    metadata = _read_metadata(capture)
    if metadata.width < 1 or metadata.height < 1:
        capture.release()
        raise ProcessingError(f"Video has invalid dimensions: {metadata.width}x{metadata.height}")

    writer_fps = metadata.fps if metadata.fps > 0 else float(active.tracking.frame_rate)
    if writer_fps <= 0:
        writer_fps = 30.0

    filename = output_filename or f"{source.stem}_annotated.mp4"
    output_path = safe_output_path(active.video_output_dir, filename)

    active_detector = detector or get_detector(active)
    active_tracker = None
    owns_tracker = False
    owns_counter = False
    if tracking_enabled:
        if tracker is not None:
            active_tracker = tracker
        else:
            active_tracker = Tracker(active)
            owns_tracker = True

    if active_counter is None and analytics_enabled:
        owns_counter = True
        resolved_line = counting_line
        if resolved_line is None:
            resolved_line = virtual_line
        if resolved_line is None:
            resolved_line = line
        limit = trajectory_limit if trajectory_limit is not None else max_trajectory_points
        active_counter = ObjectCounter(counting_line=resolved_line, trajectory_limit=limit or 30)

    frames_processed = 0
    total_detections = 0
    inference_ms_total = 0.0
    writer: cv2.VideoWriter | None = None
    started_at = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                if frames_processed == 0:
                    raise ProcessingError(f"No readable frames found in video: {source}")
                break
            if frame is None:
                raise ProcessingError(f"Failed to read a frame from video: {source}")

            valid_frame = validate_frame(frame)
            if valid_frame.shape[1] != metadata.width or valid_frame.shape[0] != metadata.height:
                # Keep the writer dimensions stable even if a decoder reports
                # slightly different frame sizes.
                pass

            result: DetectionResult = active_detector.detect(valid_frame)
            if active_tracker is not None:
                current_tracks = active_tracker.update(result.detections)
                if active_counter is not None:
                    active_counter.process(current_tracks)
                annotated = annotate_tracked_frame(valid_frame, current_tracks)
            else:
                annotated = annotate_image(valid_frame, result.detections)

            if writer is None:
                writer = cv2.VideoWriter(
                    str(output_path),
                    _video_fourcc(output_path),
                    writer_fps,
                    (metadata.width, metadata.height),
                )
                if not writer.isOpened():
                    raise ProcessingError(f"Cannot initialize video writer: {output_path}")

            writer.write(annotated)

            frames_processed += 1
            total_detections += result.total_detections
            inference_ms_total += result.inference_ms

        if writer is not None:
            writer.release()
            writer = None
            converted = _convert_video_to_h264(output_path)
            converted_path = (
                output_path.with_name(output_path.stem + "_h264.mp4") if converted else None
            )
            if converted_path is not None and not converted_path.exists():
                converted_path = None

        processing_seconds = time.perf_counter() - started_at
        average_inference_ms = (
            round(inference_ms_total / frames_processed, 2) if frames_processed else 0.0
        )
        processing_fps = frames_processed / processing_seconds if processing_seconds > 0 else 0.0
        unique_tracks = len(active_tracker.tracks) if active_tracker is not None else 0

        analytics_result: VideoAnalytics | None = None
        if analytics_enabled and active_counter is not None:
            analytics_result = build_video_analytics(
                total_unique=active_counter.total_unique,
                unique_counts=active_counter.unique_counts,
                total_crossings=active_counter.total_crossings,
                in_count=active_counter.in_count,
                out_count=active_counter.out_count,
                directional_counts=active_counter.directional_counts,
                frames_processed=frames_processed,
                total_frames=metadata.frame_count,
                processing_seconds=processing_seconds,
                processing_fps=processing_fps,
                trajectories=active_counter.trajectories,
                counting_line=active_counter.counting_line,
            )

        export_target = analytics_export_path or export_path
        if export_target is not None and analytics_result is not None:
            analytics_result.export(export_target)

        logger.info(
            "Processed %s: %d frame(s), %d detection(s), %d track(s), saved %s",
            source.name,
            frames_processed,
            total_detections,
            unique_tracks,
            output_path,
        )
        return VideoProcessingResult(
            video_path=source,
            output_path=output_path,
            annotated_video_path=output_path,
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
            total_frames=metadata.frame_count,
            duration_seconds=metadata.duration_seconds,
            frames_processed=frames_processed,
            total_detections=total_detections,
            average_inference_ms=average_inference_ms,
            processing_seconds=processing_seconds,
            processing_fps=processing_fps,
            tracking_enabled=tracking_enabled,
            unique_tracks=unique_tracks,
            analytics_enabled=analytics_enabled,
            analytics=analytics_result,
            analytics_result=analytics_result,
            counting_result=analytics_result,
            unique_counts=(active_counter.unique_counts if active_counter is not None else {}),
            counts_by_class=(active_counter.unique_counts if active_counter is not None else {}),
            total_crossings=(active_counter.total_crossings if active_counter is not None else 0),
            in_count=(active_counter.in_count if active_counter is not None else 0),
            out_count=(active_counter.out_count if active_counter is not None else 0),
            directional_counts=(
                active_counter.directional_counts if active_counter is not None else {}
            ),
            trajectories=(active_counter.trajectories if active_counter is not None else {}),
            browser_video_path=converted_path,
            converted_video_path=converted_path,
            playback_video_path=converted_path,
            h264_video_path=converted_path,
            metadata=metadata,
        )
    except Exception as exc:
        if output_path.exists():
            with contextlib.suppress(OSError):
                output_path.unlink()
        is_project_error = isinstance(
            exc, (ValidationError, ProcessingError, ConfigurationError, FileHandlingError)
        )
        if is_project_error:
            raise
        raise ProcessingError(f"Video processing failed: {exc}") from exc
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if owns_tracker and active_tracker is not None:
            active_tracker.close()
        if owns_counter and active_counter is not None:
            active_counter.close()


# Common aliases for callers and tests.
process_video_file = process_video
run_video_processing = process_video
extract_video_metadata = get_video_metadata
read_video_metadata = get_video_metadata
