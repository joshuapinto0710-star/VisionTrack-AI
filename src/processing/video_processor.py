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
    empty_detection_frames: int = 0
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
    per_line_counts: dict[str, Any] = field(default_factory=dict)
    trajectories: dict[str, Any] = field(default_factory=dict)
    crossing_events: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    started_from_frame: int = 0
    max_active_tracks: int = 0
    average_active_tracks: float = 0.0
    tracking_diagnostics: dict[str, Any] = field(default_factory=dict)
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

    On success it writes a separate file named ``<stem>_h264.mp4`` next to the
    original and returns True. The original file is left untouched. Missing
    FFmpeg or any conversion failure returns False and leaves no new file.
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


class VideoProcessingSession:
    """Chunked, interruptible video processing for one video.

    The session owns the capture, writer, tracker, counter and the single
    loaded detector for one run. Callers can process a few frames or a short
    time slice per call with :meth:`step`, then call :meth:`finalize` to get
    the :class:`VideoProcessingResult`. This lets a UI update progress and
    accept a stop request between chunks without background threads.

    ``stop()`` requests a safe stop. The frames already written remain a valid
    video and the result has ``interrupted=True``. :meth:`abort` releases
    resources and removes a partial output file after an error.
    """

    def __init__(
        self,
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
        progress_callback: Any = None,
        interrupt_event: Any = None,
        start_frame: int = 0,
        max_frames: int | None = None,
        keep_last_frame: bool = False,
    ) -> None:
        if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
            raise ValidationError(
                f"start_frame must be a non-negative integer, got {start_frame!r}"
            )
        if max_frames is not None and (
            isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1
        ):
            raise ValidationError(f"max_frames must be a positive integer, got {max_frames!r}")
        if detector is not None and settings is not None and settings != detector.settings:
            raise ConfigurationError("settings and detector must use the same configuration")
        if tracker is not None and settings is not None and settings != tracker.settings:
            raise ConfigurationError("settings and tracker must use the same configuration")
        if tracker is not None and detector is not None and detector.settings != tracker.settings:
            raise ConfigurationError("detector and tracker must use the same configuration")

        active = detector.settings if detector is not None else (settings or load_settings())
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

        self._closed = False
        self._finalized = False
        self._finished = False
        self._interrupted = False
        self._stop_requested = False
        self._result: VideoProcessingResult | None = None
        self._capture = capture
        self._active_tracker: Tracker | None = None
        self._active_counter: ObjectCounter | None = None
        self._owns_tracker = False
        self._owns_counter = False
        self._writer: cv2.VideoWriter | None = None
        self._converted_path: Path | None = None
        self._last_annotated_frame: Any = None
        self._inference_ms_total = 0.0
        self._total_detections = 0
        self._empty_detection_frames = 0
        self._active_tracks_sum = 0
        self._max_active_tracks = 0
        self._frames_processed = 0
        self.last_frame_index: int | None = None

        try:
            metadata = _read_metadata(capture)
            if metadata.width < 1 or metadata.height < 1:
                raise ProcessingError(
                    f"Video has invalid dimensions: {metadata.width}x{metadata.height}"
                )
        except Exception:
            capture.release()
            raise

        self.video_path = source
        self.settings = active
        self.metadata = metadata
        self.analytics_enabled = analytics_enabled
        self.tracking_enabled = tracking_enabled
        self.max_frames = max_frames
        self.keep_last_frame = keep_last_frame
        self.progress_callback = progress_callback
        self.interrupt_event = interrupt_event
        self.analytics_export_path = analytics_export_path or export_path
        self._started_at = 0.0
        self.output_width = metadata.width
        self.output_height = metadata.height

        writer_fps = metadata.fps if metadata.fps > 0 else float(active.tracking.frame_rate)
        self._writer_fps = writer_fps if writer_fps > 0 else 30.0

        filename = output_filename or f"{source.stem}_annotated.mp4"
        self.output_path = safe_output_path(active.video_output_dir, filename)

        self._detector = detector or get_detector(active)
        self._confidence = (
            active.rtdetr_confidence_threshold
            if getattr(active, "detector_backend", "rf_detr") == "rtdetr"
            else active.confidence_threshold
        )
        if tracking_enabled:
            if tracker is not None:
                self._active_tracker = tracker
            else:
                tracker_frame_rate = round(metadata.fps) if metadata.fps > 0 else None
                self._active_tracker = Tracker(active, frame_rate=tracker_frame_rate)
                self._owns_tracker = True
        if active_counter is None and analytics_enabled:
            self._owns_counter = True
            resolved_line = counting_line
            if resolved_line is None:
                resolved_line = virtual_line
            if resolved_line is None:
                resolved_line = line
            limit = trajectory_limit if trajectory_limit is not None else max_trajectory_points
            active_counter = ObjectCounter(
                counting_line=resolved_line, trajectory_limit=limit or 30
            )
        self._active_counter = active_counter

        # Skip leading frames without decoding full images for segmented runs.
        skipped_start = 0
        for _ in range(start_frame):
            if not capture.grab():
                break
            skipped_start += 1
        self.skipped_start = skipped_start
        remaining_total = (
            max(metadata.frame_count - skipped_start, 0) if metadata.frame_count > 0 else 0
        )
        if max_frames and remaining_total:
            planned_total: int | None = min(max_frames, remaining_total)
        elif max_frames:
            planned_total = max_frames
        else:
            planned_total = remaining_total
        self.planned_total = planned_total
        self._started_at = time.perf_counter()

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def last_annotated_frame(self) -> Any:
        return self._last_annotated_frame

    @property
    def elapsed_seconds(self) -> float:
        if self._started_at <= 0:
            return 0.0
        return max(0.0, time.perf_counter() - self._started_at)

    def estimated_remaining_seconds(self) -> float | None:
        """Return a simple linear ETA in seconds, or None when not available."""
        done = self._frames_processed
        total = self.planned_total
        elapsed = self.elapsed_seconds
        if not total or done < 1 or elapsed <= 0:
            return None
        remaining = max(int(total) - done, 0)
        return elapsed / done * remaining

    def diagnostics(self) -> dict[str, Any]:
        """Return tracker diagnostics for the current run."""
        if self._active_tracker is None:
            return {}
        return self._active_tracker.diagnostics()

    # ------------------------------------------------------------------ #
    # Control
    # ------------------------------------------------------------------ #
    def stop(self) -> None:
        """Request a safe stop at the next frame boundary."""
        self._stop_requested = True

    def _wants_interrupt(self) -> bool:
        if self._stop_requested:
            return True
        if self.interrupt_event is None:
            return False
        try:
            if hasattr(self.interrupt_event, "is_set"):
                return bool(self.interrupt_event.is_set())
            if callable(self.interrupt_event):
                return bool(self.interrupt_event())
            return bool(self.interrupt_event)
        except Exception:
            return False

    def step(
        self,
        *,
        max_frames: int | None = None,
        time_budget_seconds: float | None = None,
    ) -> bool:
        """Process frames until a limit is reached. Return True if work remains."""
        if self._closed or self._finalized:
            return False
        if self._finished:
            return False
        step_started = time.perf_counter()
        step_frames = 0
        while True:
            if self._wants_interrupt():
                self._interrupted = True
                self._finished = True
                break
            if self.max_frames is not None and self._frames_processed >= self.max_frames:
                self._finished = True
                break
            if max_frames is not None and step_frames >= max_frames:
                break
            if (
                time_budget_seconds is not None
                and step_frames > 0
                and time.perf_counter() - step_started >= time_budget_seconds
            ):
                break
            ok, frame = self._capture.read()
            if not ok:
                if self._frames_processed == 0 and not self._interrupted:
                    raise ProcessingError(f"No readable frames found in video: {self.video_path}")
                self._finished = True
                break
            if frame is None:
                raise ProcessingError(f"Failed to read a frame from video: {self.video_path}")

            valid_frame = validate_frame(frame)
            if self._writer is None:
                # Use the real first-frame size for the writer so rotation or a
                # mismatched container size does not drop or resize frames.
                self.output_height, self.output_width = valid_frame.shape[:2]

            result: DetectionResult = self._detector.detect(
                valid_frame, confidence=self._confidence
            )
            source_frame = self.skipped_start + self._frames_processed
            if self._active_tracker is not None:
                current_tracks = self._active_tracker.update(result.detections)
                active_count = len(current_tracks)
                self._active_tracks_sum += active_count
                if active_count > self._max_active_tracks:
                    self._max_active_tracks = active_count
                if self._active_counter is not None:
                    self._active_counter.process(
                        current_tracks,
                        frame_number=source_frame,
                        timestamp_seconds=(
                            source_frame / self.metadata.fps if self.metadata.fps > 0 else None
                        ),
                        video=self.video_path.name,
                        fps=self.metadata.fps,
                    )
                annotated = annotate_tracked_frame(valid_frame, current_tracks)
            else:
                annotated = annotate_image(valid_frame, result.detections)

            if self._writer is None:
                self._writer = cv2.VideoWriter(
                    str(self.output_path),
                    _video_fourcc(self.output_path),
                    self._writer_fps,
                    (self.output_width, self.output_height),
                )
                if not self._writer.isOpened():
                    raise ProcessingError(f"Cannot initialize video writer: {self.output_path}")

            self._writer.write(annotated)
            self._frames_processed += 1
            self.last_frame_index = source_frame
            self._total_detections += result.total_detections
            if result.total_detections == 0:
                self._empty_detection_frames += 1
            self._inference_ms_total += result.inference_ms
            if self.keep_last_frame:
                self._last_annotated_frame = annotated.copy()
            if self.progress_callback is not None:
                with contextlib.suppress(Exception):
                    self.progress_callback(self._frames_processed, self.planned_total)
            step_frames += 1
        return not self._finished

    def _release(self) -> None:
        if self._writer is not None:
            with contextlib.suppress(Exception):
                self._writer.release()
            self._writer = None
        with contextlib.suppress(Exception):
            self._capture.release()
        if self._owns_tracker and self._active_tracker is not None:
            with contextlib.suppress(Exception):
                self._active_tracker.close()
        if self._owns_counter and self._active_counter is not None:
            with contextlib.suppress(Exception):
                self._active_counter.close()
        self._closed = True

    def abort(self) -> None:
        """Release resources and remove the partial output after an error."""
        self._release()
        if self._result is None:
            with contextlib.suppress(OSError):
                self.output_path.unlink(missing_ok=True)
            if self._converted_path is not None:
                with contextlib.suppress(OSError):
                    self._converted_path.unlink(missing_ok=True)

    def finalize(self) -> VideoProcessingResult:
        """Close the writer and return the result for frames processed so far."""
        if self._result is not None:
            return self._result
        if self._stop_requested and not self._finished:
            # A stop requested between chunks ends the job early.
            self._interrupted = True
            self._finished = True
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            converted = _convert_video_to_h264(self.output_path)
            converted_path = (
                self.output_path.with_name(self.output_path.stem + "_h264.mp4")
                if converted
                else None
            )
            if converted_path is not None and not converted_path.exists():
                converted_path = None
            self._converted_path = converted_path

        processing_seconds = self.elapsed_seconds
        frames_processed = self._frames_processed
        average_inference_ms = (
            round(self._inference_ms_total / frames_processed, 2) if frames_processed else 0.0
        )
        processing_fps = frames_processed / processing_seconds if processing_seconds > 0 else 0.0
        unique_tracks = len(self._active_tracker.tracks) if self._active_tracker is not None else 0
        diagnostics = self.diagnostics()

        analytics_result: VideoAnalytics | None = None
        if self.analytics_enabled and self._active_counter is not None:
            analytics_result = build_video_analytics(
                total_unique=self._active_counter.total_unique,
                unique_counts=self._active_counter.unique_counts,
                total_crossings=self._active_counter.total_crossings,
                in_count=self._active_counter.in_count,
                out_count=self._active_counter.out_count,
                directional_counts=self._active_counter.directional_counts,
                frames_processed=frames_processed,
                total_frames=self.metadata.frame_count,
                processing_seconds=processing_seconds,
                processing_fps=processing_fps,
                trajectories=self._active_counter.trajectories,
                counting_line=self._active_counter.counting_line,
                metadata={
                    "video": self.video_path.name,
                    "fps": self.metadata.fps,
                    "crossing_events": self._active_counter.crossing_events,
                    "empty_detection_frames": self._empty_detection_frames,
                    "max_active_tracks": self._max_active_tracks,
                    "average_active_tracks": (
                        round(self._active_tracks_sum / frames_processed, 3)
                        if frames_processed
                        else 0.0
                    ),
                    "interrupted": self._interrupted,
                    "tracking_diagnostics": diagnostics,
                },
            )

        if self.analytics_export_path is not None and analytics_result is not None:
            analytics_result.export(self.analytics_export_path)

        logger.info(
            "Processed %s: %d frame(s), %d detection(s), %d track(s), saved %s",
            self.video_path.name,
            frames_processed,
            self._total_detections,
            unique_tracks,
            self.output_path,
        )
        converted_path = self._converted_path
        counter = self._active_counter
        result = VideoProcessingResult(
            video_path=self.video_path,
            output_path=self.output_path,
            annotated_video_path=self.output_path,
            width=self.output_width,
            height=self.output_height,
            fps=self.metadata.fps,
            total_frames=self.metadata.frame_count,
            duration_seconds=self.metadata.duration_seconds,
            frames_processed=frames_processed,
            total_detections=self._total_detections,
            empty_detection_frames=self._empty_detection_frames,
            average_inference_ms=average_inference_ms,
            processing_seconds=processing_seconds,
            processing_fps=processing_fps,
            tracking_enabled=self.tracking_enabled,
            unique_tracks=unique_tracks,
            analytics_enabled=self.analytics_enabled,
            analytics=analytics_result,
            analytics_result=analytics_result,
            counting_result=analytics_result,
            unique_counts=(counter.unique_counts if counter is not None else {}),
            counts_by_class=(counter.unique_counts if counter is not None else {}),
            total_crossings=(counter.total_crossings if counter is not None else 0),
            in_count=(counter.in_count if counter is not None else 0),
            out_count=(counter.out_count if counter is not None else 0),
            directional_counts=(counter.directional_counts if counter is not None else {}),
            per_line_counts=(counter.per_line_counts if counter is not None else {}),
            trajectories=(counter.trajectories if counter is not None else {}),
            crossing_events=(counter.crossing_events if counter is not None else []),
            interrupted=self._interrupted,
            started_from_frame=self.skipped_start,
            max_active_tracks=self._max_active_tracks,
            average_active_tracks=(
                round(self._active_tracks_sum / frames_processed, 3) if frames_processed else 0.0
            ),
            tracking_diagnostics=diagnostics,
            browser_video_path=converted_path,
            converted_video_path=converted_path,
            playback_video_path=converted_path,
            h264_video_path=converted_path,
            metadata=self.metadata,
        )
        self._result = result
        self._finalized = True
        self._release()
        return result

    def __enter__(self) -> VideoProcessingSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._result is None:
            self.abort()
        else:
            self._release()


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
    progress_callback: Any = None,
    interrupt_event: Any = None,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> VideoProcessingResult:
    """Process a video frame by frame and save an annotated copy.

    The video is never loaded into memory in full. Frames are read, detected,
    annotated, and written one at a time. Pass a shared ``detector`` when
    processing several videos to avoid loading the model again.

    ``progress_callback(frames_done, frames_planned)`` is called after each
    frame when provided. ``interrupt_event`` may be a callable returning True
    or an object with an ``is_set()`` method; when it is truthy the loop stops
    cleanly and the partial result is returned with ``interrupted=True``.
    ``start_frame`` skips leading frames and ``max_frames`` bounds the work so
    long recordings can be processed in resumable segments.
    """
    session = VideoProcessingSession(
        video_path,
        settings,
        detector=detector,
        output_filename=output_filename,
        tracking=tracking,
        track=track,
        tracker=tracker,
        analytics=analytics,
        counting=counting,
        analyze=analyze,
        enable_analytics=enable_analytics,
        enable_counting=enable_counting,
        counter=counter,
        analytics_counter=analytics_counter,
        object_counter=object_counter,
        counting_line=counting_line,
        virtual_line=virtual_line,
        line=line,
        trajectory_limit=trajectory_limit,
        max_trajectory_points=max_trajectory_points,
        analytics_export_path=analytics_export_path,
        export_path=export_path,
        progress_callback=progress_callback,
        interrupt_event=interrupt_event,
        start_frame=start_frame,
        max_frames=max_frames,
    )
    try:
        while session.step():
            pass
        return session.finalize()
    except Exception as exc:
        session.abort()
        is_project_error = isinstance(
            exc, (ValidationError, ProcessingError, ConfigurationError, FileHandlingError)
        )
        if is_project_error:
            raise
        raise ProcessingError(f"Video processing failed: {exc}") from exc


# Common aliases for callers and tests.
process_video_file = process_video
run_video_processing = process_video
extract_video_metadata = get_video_metadata
read_video_metadata = get_video_metadata
