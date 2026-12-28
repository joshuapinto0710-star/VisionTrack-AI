"""Analytics statistics and export helpers for VisionTrack AI."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.exceptions import FileHandlingError, ValidationError
from src.file_utils import resolve_path

__all__ = [
    "VideoAnalytics",
    "AnalyticsResult",
    "VideoStatistics",
    "AnalyticsSummary",
    "VideoAnalyticsResult",
    "CountingResult",
    "Analytics",
    "StatisticsResult",
    "VideoStats",
    "summarize_counts",
    "build_video_analytics",
    "create_video_analytics",
    "export_analytics",
    "export_to_json",
    "export_to_csv",
    "save_analytics",
    "write_json",
    "write_csv",
]


def _mapping_get(mapping: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def summarize_counts(frame_counts: Any) -> dict[str, Any]:
    """Summarize per-frame count dictionaries into totals and averages."""
    frames = list(frame_counts or [])
    totals: dict[str, int] = {}
    total_detections = 0
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        for label, count in frame.items():
            try:
                value = int(count)
            except (TypeError, ValueError):
                continue
            totals[str(label)] = totals.get(str(label), 0) + value
            total_detections += value

    frame_total = len(frames)
    averages = {
        label: (value / frame_total if frame_total else 0.0) for label, value in totals.items()
    }
    result = {
        "frames": frame_total,
        "total_frames": frame_total,
        "totals": totals,
        "total_counts": totals,
        "counts": totals,
        "averages": averages,
        "average_counts": averages,
        "total": total_detections,
        "total_detections": total_detections,
    }
    return result


class VideoAnalytics:
    """Structured result for one analytics run."""

    _ALIASES = {
        "total_unique": (
            "total_unique_tracks",
            "total_unique_objects",
            "unique_objects",
            "unique_count",
            "total_tracks",
            "track_count",
            "total_unique_track_count",
        ),
        "unique_counts": (
            "counts_by_class",
            "class_counts",
            "unique_counts_by_class",
            "counts",
            "class_count",
        ),
        "total_crossings": ("crossings", "line_crossings", "total_line_crossings"),
        "in_count": ("total_in", "in_counts", "in_total", "crossings_in"),
        "out_count": ("total_out", "out_counts", "out_total", "crossings_out"),
        "directional_counts": (
            "directional_class_counts",
            "class_crossings",
            "crossings_by_class",
            "directional_counts_by_class",
        ),
        "frames_processed": ("frames", "processed_frames"),
        "total_frames": ("frame_count", "total_frame_count"),
        "processing_seconds": (
            "duration",
            "processing_duration",
            "processing_duration_seconds",
            "duration_seconds",
        ),
        "processing_fps": ("fps", "effective_fps", "effective_processing_fps"),
        "trajectories": ("paths", "history", "track_trajectories"),
    }

    def __init__(
        self,
        total_unique: int = 0,
        unique_counts: Mapping[str, int] | None = None,
        total_crossings: int = 0,
        in_count: int = 0,
        out_count: int = 0,
        directional_counts: Mapping[str, Any] | None = None,
        frames_processed: int = 0,
        total_frames: int = 0,
        processing_seconds: float = 0.0,
        processing_fps: float = 0.0,
        trajectories: Mapping[Any, Any] | None = None,
        counting_line: Any = None,
        metadata: Mapping[str, Any] | None = None,
        created_at: str | None = None,
        **kwargs: Any,
    ) -> None:
        values = {
            "total_unique": total_unique,
            "unique_counts": dict(unique_counts or {}),
            "total_crossings": total_crossings,
            "in_count": in_count,
            "out_count": out_count,
            "directional_counts": {
                str(key): (value if not isinstance(value, Mapping) else dict(value))
                for key, value in (directional_counts or {}).items()
            },
            "frames_processed": frames_processed,
            "total_frames": total_frames,
            "processing_seconds": processing_seconds,
            "processing_fps": processing_fps,
            "trajectories": dict(trajectories or {}),
            "counting_line": counting_line,
            "metadata": dict(metadata or {}),
            "created_at": created_at or datetime.now(UTC).isoformat(),
        }

        # Apply aliases supplied through kwargs.
        for canonical, aliases in self._ALIASES.items():
            for alias in aliases:
                if alias in kwargs and kwargs[alias] is not None:
                    values[canonical] = kwargs[alias]
        for key, value in kwargs.items():
            if key in values:
                values[key] = value
            elif key in ("extra", "details") and isinstance(value, Mapping):
                values["metadata"].update(value)

        self.total_unique = int(values["total_unique"])
        self.unique_counts = dict(values["unique_counts"])
        self.total_crossings = int(values["total_crossings"])
        self.in_count = int(values["in_count"])
        self.out_count = int(values["out_count"])
        self.directional_counts = dict(values["directional_counts"])
        self.frames_processed = int(values["frames_processed"])
        self.total_frames = int(values["total_frames"])
        self.processing_seconds = float(values["processing_seconds"])
        self.processing_fps = float(values["processing_fps"])
        self.trajectories = dict(values["trajectories"])
        self.counting_line = values["counting_line"]
        self.metadata = dict(values["metadata"])
        self.created_at = str(values["created_at"])

        # Keep alias attributes in sync.
        self.total_unique_tracks = self.total_unique
        self.total_unique_objects = self.total_unique
        self.unique_objects = self.total_unique
        self.unique_count = self.total_unique
        self.total_tracks = self.total_unique
        self.track_count = self.total_unique
        self.counts_by_class = dict(self.unique_counts)
        self.class_counts = dict(self.unique_counts)
        self.unique_counts_by_class = dict(self.unique_counts)
        self.counts = dict(self.unique_counts)
        self.crossings = self.total_crossings
        self.line_crossings = self.total_crossings
        self.total_line_crossings = self.total_crossings
        self.total_in = self.in_count
        self.in_counts = self.in_count
        self.in_total = self.in_count
        self.crossings_in = self.in_count
        self.total_out = self.out_count
        self.out_counts = self.out_count
        self.out_total = self.out_count
        self.crossings_out = self.out_count
        self.directional_class_counts = dict(self.directional_counts)
        self.class_crossings = dict(self.directional_counts)
        self.crossings_by_class = dict(self.directional_counts)
        self.directional_counts_by_class = dict(self.directional_counts)
        self.frames = self.frames_processed
        self.processed_frames = self.frames_processed
        self.frame_count = self.total_frames
        self.total_frame_count = self.total_frames
        self.duration = self.processing_seconds
        self.processing_duration = self.processing_seconds
        self.processing_duration_seconds = self.processing_seconds
        self.duration_seconds = self.processing_seconds
        self.fps = self.processing_fps
        self.effective_fps = self.processing_fps
        self.effective_processing_fps = self.processing_fps
        self.paths = dict(self.trajectories)
        self.history = dict(self.trajectories)
        self.track_trajectories = dict(self.trajectories)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_unique": self.total_unique,
            "total_unique_tracks": self.total_unique,
            "total_unique_objects": self.total_unique,
            "unique_counts": self.unique_counts,
            "counts_by_class": self.unique_counts,
            "class_counts": self.unique_counts,
            "total_crossings": self.total_crossings,
            "crossings": self.total_crossings,
            "line_crossings": self.total_crossings,
            "in_count": self.in_count,
            "total_in": self.in_count,
            "out_count": self.out_count,
            "total_out": self.out_count,
            "directional_counts": self.directional_counts,
            "frames_processed": self.frames_processed,
            "total_frames": self.total_frames,
            "processing_seconds": self.processing_seconds,
            "processing_duration": self.processing_seconds,
            "processing_fps": self.processing_fps,
            "trajectories": self.trajectories,
            "counting_line": (
                self.counting_line.to_dict()
                if hasattr(self.counting_line, "to_dict")
                else self.counting_line
            ),
            "metadata": self.metadata,
            "created_at": self.created_at,
        }

    def to_json_dict(self) -> dict[str, Any]:
        return self.to_dict()

    def export_json(self, path: str | Path, **kwargs: Any) -> Path:
        return export_analytics_json(self, path, **kwargs)

    def export_csv(self, path: str | Path, **kwargs: Any) -> Path:
        return export_analytics_csv(self, path, **kwargs)

    def save_json(self, path: str | Path, **kwargs: Any) -> Path:
        return self.export_json(path, **kwargs)

    def save_csv(self, path: str | Path, **kwargs: Any) -> Path:
        return self.export_csv(path, **kwargs)

    def export(self, path: str | Path, format: str | None = None, **kwargs: Any) -> Path:
        return export_analytics(self, path, format=format, **kwargs)


# Aliases.
AnalyticsResult = VideoAnalytics
VideoStatistics = VideoAnalytics
AnalyticsSummary = VideoAnalytics
VideoAnalyticsResult = VideoAnalytics
CountingResult = VideoAnalytics
Analytics = VideoAnalytics
StatisticsResult = VideoAnalytics
VideoStats = VideoAnalytics


def build_video_analytics(*args: Any, **kwargs: Any) -> VideoAnalytics:
    return VideoAnalytics(*args, **kwargs)


def create_video_analytics(*args: Any, **kwargs: Any) -> VideoAnalytics:
    return VideoAnalytics(*args, **kwargs)


def _validate_output_path(path: str | Path, expected_suffixes: tuple[str, ...]) -> Path:
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValidationError("Output path must not be empty")
    resolved = resolve_path(path)
    if resolved.suffix.lower() not in expected_suffixes:
        raise ValidationError(
            f"Output path must use one of {', '.join(expected_suffixes)}, got {resolved.suffix!r}"
        )
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FileHandlingError(f"Cannot create output directory: {resolved.parent}") from exc
    return resolved


def export_analytics_json(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    resolved = _validate_output_path(path, (".json",))
    payload = analytics.to_dict() if hasattr(analytics, "to_dict") else dict(analytics)
    extra = kwargs.get("extra")
    if isinstance(extra, Mapping):
        payload.update(extra)
    try:
        resolved.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        raise FileHandlingError(f"Cannot write JSON export: {resolved}") from exc
    return resolved


def export_analytics_csv(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    resolved = _validate_output_path(path, (".csv",))
    data = analytics.to_dict() if hasattr(analytics, "to_dict") else dict(analytics)
    rows: list[list[Any]] = [["metric", "value"]]
    for key in (
        "total_unique",
        "total_crossings",
        "in_count",
        "out_count",
        "frames_processed",
        "total_frames",
        "processing_seconds",
        "processing_fps",
    ):
        if key in data:
            rows.append([key, data[key]])
    unique_counts = data.get("unique_counts", {})
    if isinstance(unique_counts, Mapping):
        for label, count in sorted(unique_counts.items()):
            rows.append([f"unique_{label}", count])
    directional = data.get("directional_counts", {})
    if isinstance(directional, Mapping):
        for label, values in sorted(directional.items()):
            if isinstance(values, Mapping):
                rows.append([f"{label}_in", values.get("in", 0)])
                rows.append([f"{label}_out", values.get("out", 0)])
    try:
        with resolved.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerows(rows)
    except OSError as exc:
        raise FileHandlingError(f"Cannot write CSV export: {resolved}") from exc
    return resolved


def export_analytics(
    analytics: Any, path: str | Path, format: str | None = None, **kwargs: Any
) -> Path:
    suffix = Path(path).suffix.lower()
    if format is None:
        format = "json" if suffix == ".json" else "csv" if suffix == ".csv" else None
    if format == "json":
        return export_analytics_json(analytics, path, **kwargs)
    if format == "csv":
        return export_analytics_csv(analytics, path, **kwargs)
    raise ValidationError("Export format must be 'json' or 'csv'")


def export_to_json(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    return export_analytics_json(analytics, path, **kwargs)


def export_to_csv(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    return export_analytics_csv(analytics, path, **kwargs)


def save_analytics(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    return export_analytics(analytics, path, **kwargs)


def write_json(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    return export_analytics_json(analytics, path, **kwargs)


def write_csv(analytics: Any, path: str | Path, **kwargs: Any) -> Path:
    return export_analytics_csv(analytics, path, **kwargs)


# Convenience import for counter exports.
try:
    from src.analytics.counter import ObjectCounter

    def export_counter(counter: ObjectCounter, path: str | Path, **kwargs: Any) -> Path:
        return export_analytics(
            counter.to_dict() if hasattr(counter, "to_dict") else counter, path, **kwargs
        )

except Exception:  # pragma: no cover
    pass
