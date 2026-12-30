"""Object counting and line-crossing analytics for VisionTrack AI.

The module is intentionally independent from detection, tracking, and video
processing. It consumes the persistent ``Track`` objects produced by the tracker
and turns them into unique counts, directional line crossings, and bounded
trajectory histories.

Counting semantics: a "unique object" is one unique track ID, not one physical
object. Static objects, carried accessories, and fragmented or merged tracks can
therefore inflate or distort counts. No class is excluded automatically; any
exclusion must be configured explicitly by the caller.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.exceptions import ConfigurationError, FileHandlingError, ValidationError
from src.file_utils import resolve_path
from src.tracking.tracker import Track

_EPSILON = 1e-9
_DEFAULT_TRAJECTORY_LIMIT = 30


def _as_point(value: Any) -> tuple[float, float]:
    """Convert several common point representations to ``(x, y)``."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValidationError(f"Point must contain two values, got {value!r}")
        return float(value[0]), float(value[1])
    if isinstance(value, Mapping):
        if "x" in value and "y" in value:
            return float(value["x"]), float(value["y"])
        if "X" in value and "Y" in value:
            return float(value["X"]), float(value["Y"])
    if hasattr(value, "x") and hasattr(value, "y"):
        return float(value.x), float(value.y)
    raise ValidationError(f"Cannot convert value to a point: {value!r}")


def _side_of_line(
    start: tuple[float, float],
    end: tuple[float, float],
    point: tuple[float, float],
) -> int:
    """Return -1, 0, or 1 for the side of ``point`` relative to the line."""
    cross = (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
        point[0] - start[0]
    )
    if cross > _EPSILON:
        return 1
    if cross < -_EPSILON:
        return -1
    return 0


def _crossing_within_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    previous: tuple[float, float],
    current: tuple[float, float],
) -> bool:
    """Return True when the path ``previous -> current`` crosses the line segment.

    The path must cross the infinite line between ``start`` and ``end``, and the
    intersection point must lie between the two endpoints. A path that crosses
    the extension of the line outside the drawn segment is not a crossing.
    """
    line_dx = end[0] - start[0]
    line_dy = end[1] - start[1]
    length_sq = line_dx * line_dx + line_dy * line_dy
    if length_sq <= _EPSILON:
        return False
    previous_side = line_dx * (previous[1] - start[1]) - line_dy * (previous[0] - start[0])
    current_side = line_dx * (current[1] - start[1]) - line_dy * (current[0] - start[0])
    denominator = previous_side - current_side
    if abs(denominator) <= _EPSILON:
        return False
    t = previous_side / denominator
    if t < -_EPSILON or t > 1.0 + _EPSILON:
        return False
    intersection_x = previous[0] + t * (current[0] - previous[0])
    intersection_y = previous[1] + t * (current[1] - previous[1])
    v = ((intersection_x - start[0]) * line_dx + (intersection_y - start[1]) * line_dy) / length_sq
    return -_EPSILON <= v <= 1.0 + _EPSILON


def _track_center(track: Track) -> tuple[float, float] | None:
    box = track.last_box()
    if box is None:
        return None
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _track_id(track: Track) -> int:
    return int(track.track_id)


def _track_label(track: Track) -> str:
    return str(track.label)


@dataclass
class CountingLine:
    """A virtual line used for directional crossing counts."""

    start: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (0.0, 0.0)
    name: str = "counting_line"
    in_side: int = 1

    def __init__(
        self,
        *args: Any,
        start: Any = None,
        end: Any = None,
        p1: Any = None,
        p2: Any = None,
        a: Any = None,
        b: Any = None,
        points: Any = None,
        coords: Any = None,
        line: Any = None,
        x1: float | None = None,
        y1: float | None = None,
        x2: float | None = None,
        y2: float | None = None,
        name: str = "counting_line",
        in_side: int = 1,
        direction: int | None = None,
        orientation: str | None = None,
        dead_zone: float | None = None,
        **kwargs: Any,
    ) -> None:
        if len(args) == 1:
            kwargs.setdefault("line", args[0])
            args = ()
        # Ensure the local line variable is set from kwargs when args are used
        if "line" in kwargs and line is None:
            line = kwargs["line"]

        resolved_start: Any = start
        resolved_end: Any = end

        if resolved_start is None:
            resolved_start = p1 if p1 is not None else a
        if resolved_end is None:
            resolved_end = p2 if p2 is not None else b

        if resolved_start is None or resolved_end is None:
            if points is not None:
                point_list = list(points)
                if len(point_list) >= 2:
                    resolved_start = point_list[0]
                    resolved_end = point_list[1]
            if coords is not None:
                coord_list = list(coords)
                if len(coord_list) >= 2 and not isinstance(coord_list[0], (int, float)):
                    resolved_start = coord_list[0]
                    resolved_end = coord_list[1]
                elif len(coord_list) == 4:
                    x1 = coord_list[0]
                    y1 = coord_list[1]
                    x2 = coord_list[2]
                    y2 = coord_list[3]
            if line is not None:
                if (
                    isinstance(line, (tuple, list))
                    and len(line) == 4
                    and all(isinstance(v, (int, float)) for v in line)
                ):
                    x1, y1, x2, y2 = (float(v) for v in line)
                elif isinstance(line, (tuple, list)) and len(line) >= 2:
                    resolved_start = line[0]
                    resolved_end = line[1]

        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            resolved_start = (x1, y1)
            resolved_end = (x2, y2)

        if (
            resolved_start is None
            and resolved_end is None
            and len(args) >= 4
            and all(isinstance(v, (int, float)) for v in args[:4])
        ):
            resolved_start = (args[0], args[1])
            resolved_end = (args[2], args[3])
            args = args[4:]

        if resolved_start is None and resolved_end is None and len(args) >= 2:
            resolved_start = args[0]
            resolved_end = args[1]
            args = args[2:]

        if resolved_start is None or resolved_end is None:
            raise ValidationError("A counting line requires start and end points")

        self.start = _as_point(resolved_start)
        self.end = _as_point(resolved_end)
        self.name = str(name or kwargs.get("name") or "counting_line")
        if direction is not None:
            in_side = int(direction)
        if orientation is not None:
            lowered = str(orientation).lower()
            if lowered in ("horizontal", "top_to_bottom", "down", "downward"):
                in_side = 1
            elif lowered in ("bottom_to_top", "up", "upward"):
                in_side = -1
        if int(in_side) not in (-1, 1):
            raise ConfigurationError(f"in_side must be -1 or 1, got {in_side}")
        self.in_side = int(in_side)
        if dead_zone is None:
            dead_zone = kwargs.get("dead_zone", kwargs.get("hysteresis", 5.0))
        try:
            dead_zone_value = float(dead_zone)
        except (TypeError, ValueError):
            dead_zone_value = 5.0
        if dead_zone_value < 0:
            dead_zone_value = 0.0
        self.dead_zone = dead_zone_value
        self.validate()

    def validate(self) -> None:
        if self.start == self.end:
            raise ConfigurationError("Counting line start and end must be different")
        if self.in_side not in (-1, 1):
            raise ConfigurationError("in_side must be -1 or 1")

    @property
    def x1(self) -> float:
        return self.start[0]

    @property
    def y1(self) -> float:
        return self.start[1]

    @property
    def x2(self) -> float:
        return self.end[0]

    @property
    def y2(self) -> float:
        return self.end[1]

    @property
    def p1(self) -> tuple[float, float]:
        return self.start

    @property
    def p2(self) -> tuple[float, float]:
        return self.end

    def side(self, point: Any) -> int:
        return _side_of_line(self.start, self.end, _as_point(point))

    def signed_distance(self, point: Any) -> float:
        """Signed perpendicular distance (in pixels) from ``point`` to the line."""
        point_x, point_y = _as_point(point)
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = (dx * dx + dy * dy) ** 0.5
        if length <= _EPSILON:
            return 0.0
        cross = dx * (point_y - self.start[1]) - dy * (point_x - self.start[0])
        return float(cross / length)

    def crosses(self, previous: Any, current: Any) -> tuple[bool, str | None]:
        """Return whether movement crosses the line and the crossing direction."""
        previous_point = _as_point(previous)
        current_point = _as_point(current)
        previous_side = self.side(previous_point)
        current_side = self.side(current_point)
        if previous_side == 0:
            return False, None
        if current_side == 0:
            return False, None
        if previous_side == current_side:
            return False, None
        if not _crossing_within_segment(self.start, self.end, previous_point, current_point):
            return False, None
        if previous_side < 0 < current_side:
            direction_name = "in" if self.in_side > 0 else "out"
        else:
            direction_name = "out" if self.in_side > 0 else "in"
        return True, direction_name

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": list(self.start),
            "end": list(self.end),
            "name": self.name,
            "in_side": self.in_side,
        }

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, CountingLine):
            return False
        return self.start == other.start and self.end == other.end and self.in_side == other.in_side

    def __hash__(self) -> int:
        return hash((self.start, self.end, self.in_side))


# Backward/alternative names.
VirtualLine = CountingLine
Line = CountingLine
CountLine = CountingLine
CrossingLine = CountingLine
VirtualCountingLine = CountingLine


@dataclass
class Trajectory:
    """Bounded history of center points for one track."""

    track_id: int
    label: str = ""
    points: list[tuple[float, float]] = field(default_factory=list)

    def append(self, point: tuple[float, float], limit: int) -> None:
        self.points.append(point)
        if limit > 0 and len(self.points) > limit:
            del self.points[: len(self.points) - limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "points": [list(p) for p in self.points],
        }


TrackTrajectory = Trajectory
TrackHistory = Trajectory


class ObjectCounter:
    """Stateful unique-object, crossing, and trajectory counter."""

    def __init__(
        self,
        counting_line: Any = None,
        *,
        line: Any = None,
        virtual_line: Any = None,
        lines: Any = None,
        trajectory_limit: int = _DEFAULT_TRAJECTORY_LIMIT,
        max_trajectory_points: int | None = None,
        max_history: int | None = None,
        history_limit: int | None = None,
        track_buffer: int | None = None,
        name: str = "object_counter",
        dead_zone: float | None = None,
        hysteresis: float | None = None,
        line_dead_zone: float | None = None,
        crossing_dead_zone: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_line = counting_line
        if resolved_line is None:
            resolved_line = line
        if resolved_line is None:
            resolved_line = virtual_line
        if resolved_line is None:
            resolved_line = kwargs.get("counting_line")
        if resolved_line is None:
            resolved_line = kwargs.get("line")
        if resolved_line is None:
            resolved_line = kwargs.get("virtual_line")

        self.counting_line: CountingLine | None = None
        if resolved_line is not None:
            if isinstance(resolved_line, CountingLine):
                self.counting_line = resolved_line
            elif (
                isinstance(resolved_line, (tuple, list))
                and len(resolved_line) == 4
                and all(isinstance(value, (int, float)) for value in resolved_line)
            ):
                self.counting_line = CountingLine(
                    (resolved_line[0], resolved_line[1]),
                    (resolved_line[2], resolved_line[3]),
                )
            elif isinstance(resolved_line, (tuple, list)) and len(resolved_line) == 2:
                self.counting_line = CountingLine(resolved_line[0], resolved_line[1])
            else:
                self.counting_line = CountingLine(resolved_line)

        # A counter supports one or more counting lines. Each line keeps its own
        # side state per track, direction counts and class counts; totals are
        # summed across lines. ``counting_line`` remains the first line for
        # backward compatibility with single-line callers.
        parsed_lines: list[CountingLine] = []
        if self.counting_line is not None:
            parsed_lines.append(self.counting_line)
        if lines is not None:
            for item in list(lines):
                parsed_lines.append(item if isinstance(item, CountingLine) else CountingLine(item))
        self.counting_lines: list[CountingLine] = parsed_lines
        self.counting_line = parsed_lines[0] if parsed_lines else None
        used_labels: dict[str, int] = {}
        self._line_labels: list[str] = []
        for counting in parsed_lines:
            base_label = counting.name or "counting_line"
            count = used_labels.get(base_label, 0) + 1
            used_labels[base_label] = count
            self._line_labels.append(base_label if count == 1 else f"{base_label}_{count}")

        limit = trajectory_limit
        for candidate in (
            max_trajectory_points,
            max_history,
            history_limit,
            kwargs.get("trajectory_limit"),
        ):
            if candidate is not None:
                limit = candidate
        if limit is None:
            limit = _DEFAULT_TRAJECTORY_LIMIT
        try:
            limit_int = int(limit)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"trajectory_limit must be an integer, got {limit!r}") from exc
        if limit_int < 1:
            raise ConfigurationError(f"trajectory_limit must be at least 1, got {limit_int}")
        self.trajectory_limit = limit_int

        if track_buffer is not None and int(track_buffer) < 1:
            raise ConfigurationError(f"track_buffer must be at least 1, got {track_buffer}")

        resolved_dead_zone = dead_zone
        if resolved_dead_zone is None:
            resolved_dead_zone = hysteresis
        if resolved_dead_zone is None:
            resolved_dead_zone = line_dead_zone
        if resolved_dead_zone is None:
            resolved_dead_zone = crossing_dead_zone
        if resolved_dead_zone is None:
            resolved_dead_zone = kwargs.get("dead_zone", kwargs.get("hysteresis"))
        if resolved_dead_zone is None and self.counting_line is not None:
            resolved_dead_zone = getattr(self.counting_line, "dead_zone", None)
        if resolved_dead_zone is None:
            resolved_dead_zone = 5.0
        try:
            resolved_dead_zone = float(resolved_dead_zone)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"dead_zone must be a number, got {resolved_dead_zone!r}"
            ) from exc
        if resolved_dead_zone < 0:
            resolved_dead_zone = 0.0
        self.dead_zone = resolved_dead_zone
        for counting in self.counting_lines:
            counting.dead_zone = self.dead_zone

        self.name = str(name)
        self._seen_track_ids: set[int] = set()
        self._track_labels: dict[int, str] = {}
        self._last_centers: dict[int, tuple[float, float]] = {}
        self._line_states: list[dict[str, Any]] = [
            {
                "line": counting,
                "last_sides": {},
                "last_outside_centers": {},
                "last_outside_frames": {},
                "in": 0,
                "out": 0,
                "by_class": {},
            }
            for counting in self.counting_lines
        ]
        self._video: str | None = None
        self._source_fps: float | None = None
        self._last_source_frame: int | None = None
        self._last_timestamp: float | None = None
        self._trajectories: dict[int, Trajectory] = {}
        self._crossing_events: list[dict[str, Any]] = []
        self._in_count = 0
        self._out_count = 0
        self._crossings_by_class: dict[str, dict[str, int]] = {}
        self._frame_count = 0
        self._reset_count = 0

    # ------------------------------------------------------------------ #
    # Public state
    # ------------------------------------------------------------------ #
    @property
    def unique_track_ids(self) -> set[int]:
        return set(self._seen_track_ids)

    @property
    def seen_track_ids(self) -> set[int]:
        return set(self._seen_track_ids)

    @property
    def total_unique(self) -> int:
        return len(self._seen_track_ids)

    @property
    def total_unique_tracks(self) -> int:
        return self.total_unique

    @property
    def total_unique_objects(self) -> int:
        return self.total_unique

    @property
    def unique_count(self) -> int:
        return self.total_unique

    @property
    def unique_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for track_id in self._seen_track_ids:
            label = self._track_labels.get(track_id, "unknown")
            counts[label] = counts.get(label, 0) + 1
        return counts

    @property
    def counts_by_class(self) -> dict[str, int]:
        return dict(self.unique_counts)

    @property
    def class_counts(self) -> dict[str, int]:
        return dict(self.unique_counts)

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.unique_counts)

    @property
    def in_count(self) -> int:
        return self._in_count

    @property
    def total_in(self) -> int:
        return self._in_count

    @property
    def out_count(self) -> int:
        return self._out_count

    @property
    def total_out(self) -> int:
        return self._out_count

    @property
    def total_crossings(self) -> int:
        return self._in_count + self._out_count

    @property
    def crossings(self) -> int:
        return self.total_crossings

    @property
    def line_crossings(self) -> int:
        return self.total_crossings

    @property
    def directional_counts(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for label, values in self._crossings_by_class.items():
            result[label] = {
                "in": int(values.get("in", 0)),
                "out": int(values.get("out", 0)),
                "total": int(values.get("in", 0) + values.get("out", 0)),
            }
        return result

    @property
    def crossings_by_class(self) -> dict[str, dict[str, int]]:
        return self.directional_counts

    @property
    def class_crossings(self) -> dict[str, dict[str, int]]:
        return self.directional_counts

    @property
    def directional_class_counts(self) -> dict[str, dict[str, int]]:
        return self.directional_counts

    @property
    def trajectories(self) -> dict[int, list[tuple[float, float]]]:
        return {track_id: list(item.points) for track_id, item in self._trajectories.items()}

    @property
    def track_trajectories(self) -> dict[int, list[tuple[float, float]]]:
        return self.trajectories

    @property
    def paths(self) -> dict[int, list[tuple[float, float]]]:
        return self.trajectories

    @property
    def history(self) -> dict[int, list[tuple[float, float]]]:
        return self.trajectories

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def frames_processed(self) -> int:
        return self._frame_count

    @property
    def crossing_events(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self._crossing_events]

    @property
    def per_line_counts(self) -> dict[str, dict[str, Any]]:
        """Return IN/OUT totals per counting line."""
        result: dict[str, dict[str, Any]] = {}
        for label, state in zip(self._line_labels, self._line_states, strict=False):
            result[label] = {
                "in": int(state["in"]),
                "out": int(state["out"]),
                "total": int(state["in"]) + int(state["out"]),
                "by_class": {
                    class_label: {
                        "in": int(values.get("in", 0)),
                        "out": int(values.get("out", 0)),
                        "total": int(values.get("in", 0)) + int(values.get("out", 0)),
                    }
                    for class_label, values in state["by_class"].items()
                },
            }
        return result

    @property
    def crossings_by_line(self) -> dict[str, dict[str, Any]]:
        return self.per_line_counts

    # ------------------------------------------------------------------ #
    # Updates
    # ------------------------------------------------------------------ #
    def update(self, tracks: Any = None, **context: Any) -> ObjectCounter:
        return self.process(tracks, **context)

    def process(
        self,
        tracks: Any = None,
        *,
        frame_number: int | None = None,
        timestamp_seconds: float | None = None,
        video: str | None = None,
        fps: float | None = None,
    ) -> ObjectCounter:
        """Update counts with the tracks of one frame.

        Optional context (``frame_number``, ``timestamp_seconds``, ``video``,
        ``fps``) is stored with crossing events so each event can be traced back
        to the source video, frame and time. It does not change counting logic.
        """
        track_list = self._coerce_tracks(tracks)
        self._frame_count += 1
        if video is not None:
            self._video = str(video)
        if fps is not None and float(fps) > 0:
            self._source_fps = float(fps)
        if frame_number is not None:
            source_frame = int(frame_number)
        elif self._last_source_frame is not None:
            source_frame = self._last_source_frame + 1
        else:
            source_frame = self._frame_count - 1
        self._last_source_frame = source_frame
        if timestamp_seconds is not None:
            resolved_timestamp: float | None = float(timestamp_seconds)
        elif self._source_fps:
            resolved_timestamp = source_frame / self._source_fps
        else:
            resolved_timestamp = None
        self._last_timestamp = resolved_timestamp
        for track in track_list:
            track_id = _track_id(track)
            label = _track_label(track)
            self._seen_track_ids.add(track_id)
            self._track_labels[track_id] = label

            center = _track_center(track)
            if center is None:
                continue

            trajectory = self._trajectories.get(track_id)
            if trajectory is None:
                trajectory = Trajectory(track_id=track_id, label=label)
                self._trajectories[track_id] = trajectory
            trajectory.label = label
            trajectory.append(center, self.trajectory_limit)

            for state in self._line_states:
                counting_line = state["line"]
                last_sides = state["last_sides"]
                last_outside_centers = state["last_outside_centers"]
                last_outside_frames = state["last_outside_frames"]
                previous_side = int(last_sides.get(track_id, 0))
                current_side = int(counting_line.side(center))
                if self.dead_zone > 0:
                    try:
                        if abs(counting_line.signed_distance(center)) < self.dead_zone:
                            current_side = 0
                    except Exception:
                        pass
                if current_side != 0:
                    previous_outside_center = last_outside_centers.get(track_id, center)
                    if (
                        previous_side != 0
                        and previous_side != current_side
                        and _crossing_within_segment(
                            counting_line.start,
                            counting_line.end,
                            previous_outside_center,
                            center,
                        )
                    ):
                        if previous_side < 0 < current_side:
                            direction = "in" if counting_line.in_side > 0 else "out"
                        else:
                            direction = "out" if counting_line.in_side > 0 else "in"
                        if direction == "in":
                            self._in_count += 1
                            state["in"] += 1
                        else:
                            self._out_count += 1
                            state["out"] += 1
                        class_values = self._crossings_by_class.setdefault(
                            label, {"in": 0, "out": 0}
                        )
                        line_class_values = state["by_class"].setdefault(label, {"in": 0, "out": 0})
                        if direction == "in":
                            class_values["in"] += 1
                            line_class_values["in"] += 1
                        else:
                            class_values["out"] += 1
                            line_class_values["out"] += 1
                        previous_frame = last_outside_frames.get(track_id)
                        confidence = getattr(track, "confidence", None)
                        try:
                            confidence_value = (
                                round(float(confidence), 4) if confidence is not None else None
                            )
                        except (TypeError, ValueError):
                            confidence_value = None
                        self._crossing_events.append(
                            {
                                "event_id": len(self._crossing_events) + 1,
                                "video": self._video,
                                "video_id": self._video,
                                "track_id": track_id,
                                "label": label,
                                "direction": direction,
                                "counting_line_id": counting_line.name,
                                "reference_point": "center",
                                "event_provenance": "tracker_center_crossing",
                                # ``from`` is the last centre outside the dead zone that
                                # was used for the intersection test, not a dead-zone point.
                                "from": [
                                    float(previous_outside_center[0]),
                                    float(previous_outside_center[1]),
                                ],
                                "to": [float(center[0]), float(center[1])],
                                "frame": self._frame_count,
                                "source_frame": source_frame,
                                "previous_frame": previous_frame,
                                "frame_gap": (
                                    source_frame - previous_frame
                                    if previous_frame is not None
                                    else None
                                ),
                                "timestamp_seconds": (
                                    round(resolved_timestamp, 3)
                                    if resolved_timestamp is not None
                                    else None
                                ),
                                "confidence": confidence_value,
                                "track_hits": getattr(track, "hits", None),
                                "line": counting_line.to_dict(),
                                "dead_zone": self.dead_zone,
                            }
                        )
                    last_sides[track_id] = current_side
                    last_outside_centers[track_id] = center
                    last_outside_frames[track_id] = source_frame
            self._last_centers[track_id] = center

        return self

    def add(self, tracks: Any = None) -> ObjectCounter:
        return self.process(tracks)

    def ingest(self, tracks: Any = None) -> ObjectCounter:
        return self.process(tracks)

    def update_tracks(self, tracks: Any = None) -> ObjectCounter:
        return self.process(tracks)

    def process_frame(self, tracks: Any = None) -> ObjectCounter:
        return self.process(tracks)

    def count(self, tracks: Any = None) -> dict[str, int]:
        """Count unique objects in ``tracks`` and update state when tracks are given."""
        if tracks is not None:
            self.process(tracks)
        return self.unique_counts

    def count_unique(self, tracks: Any = None) -> int:
        if tracks is not None:
            self.process(tracks)
        return self.total_unique

    def count_by_class(self, tracks: Any = None) -> dict[str, int]:
        if tracks is not None:
            self.process(tracks)
        return self.unique_counts

    def reset(self) -> None:
        self._seen_track_ids.clear()
        self._track_labels.clear()
        self._last_centers.clear()
        for state in self._line_states:
            state["last_sides"].clear()
            state["last_outside_centers"].clear()
            state["last_outside_frames"].clear()
            state["in"] = 0
            state["out"] = 0
            state["by_class"].clear()
        self._last_source_frame = None
        self._last_timestamp = None
        self._trajectories.clear()
        self._crossing_events.clear()
        self._in_count = 0
        self._out_count = 0
        self._crossings_by_class.clear()
        self._frame_count = 0
        self._reset_count += 1

    def clear(self) -> None:
        self.reset()

    def close(self) -> None:
        self.reset()

    def __enter__(self) -> ObjectCounter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def trajectory_for(self, track_id: int) -> list[tuple[float, float]]:
        trajectory = self._trajectories.get(int(track_id))
        return list(trajectory.points) if trajectory is not None else []

    def get_trajectory(self, track_id: int) -> list[tuple[float, float]]:
        return self.trajectory_for(track_id)

    def get_trajectories(self) -> dict[int, list[tuple[float, float]]]:
        return self.trajectories

    def _coerce_tracks(self, tracks: Any) -> list[Track]:
        if tracks is None:
            return []
        if isinstance(tracks, Track):
            return [tracks]
        if isinstance(tracks, (list, tuple, set)):
            result: list[Track] = []
            for item in tracks:
                if isinstance(item, Track):
                    result.append(item)
                elif isinstance(item, (list, tuple)):
                    # Allow tests to pass lightweight track-like tuples? Keep strict.
                    result.extend(self._coerce_tracks(item))
                else:
                    # Duck-typed track objects are accepted.
                    if hasattr(item, "track_id") and hasattr(item, "last_box"):
                        result.append(item)  # type: ignore[arg-type]
            return result
        if hasattr(tracks, "tracks"):
            return self._coerce_tracks(tracks.tracks)
        if hasattr(tracks, "track_id") and hasattr(tracks, "last_box"):
            return [tracks]  # type: ignore[list-item]
        raise ValidationError("tracks must be a track, list of tracks, or tracking result")

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "total_unique": self.total_unique,
            "unique_counts": self.unique_counts,
            "counts_by_class": self.counts_by_class,
            "total_crossings": self.total_crossings,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "directional_counts": self.directional_counts,
            "per_line_counts": self.per_line_counts,
            "counting_lines": [line.to_dict() for line in self.counting_lines],
            "crossing_events": self.crossing_events,
            "trajectories": {
                str(track_id): [list(point) for point in points]
                for track_id, points in self.trajectories.items()
            },
            "video": self._video,
            "frames_processed": self._frame_count,
            "counting_line": self.counting_line.to_dict()
            if self.counting_line is not None
            else None,
        }

    def export_json(self, path: str | Path, **kwargs: Any) -> Path:
        return export_counter_json(self, path, **kwargs)

    def export_csv(self, path: str | Path, **kwargs: Any) -> Path:
        return export_counter_csv(self, path, **kwargs)

    def save_json(self, path: str | Path, **kwargs: Any) -> Path:
        return self.export_json(path, **kwargs)

    def save_csv(self, path: str | Path, **kwargs: Any) -> Path:
        return self.export_csv(path, **kwargs)

    def export(self, path: str | Path, format: str | None = None, **kwargs: Any) -> Path:
        return export_counter(self, path, format=format, **kwargs)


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


def export_counter_json(counter: ObjectCounter, path: str | Path, **kwargs: Any) -> Path:
    resolved = _validate_output_path(path, (".json",))
    payload = counter.to_dict()
    payload.update(kwargs.get("extra", {}) if isinstance(kwargs.get("extra"), Mapping) else {})
    try:
        resolved.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except OSError as exc:
        raise FileHandlingError(f"Cannot write JSON export: {resolved}") from exc
    return resolved


def export_counter_csv(counter: ObjectCounter, path: str | Path, **kwargs: Any) -> Path:
    resolved = _validate_output_path(path, (".csv",))
    rows: list[list[Any]] = []
    rows.append(["metric", "value"])
    rows.append(["total_unique", counter.total_unique])
    for label, count in sorted(counter.unique_counts.items()):
        rows.append([f"unique_{label}", count])
    rows.append(["total_crossings", counter.total_crossings])
    rows.append(["in_count", counter.in_count])
    rows.append(["out_count", counter.out_count])
    for label, values in sorted(counter.directional_counts.items()):
        rows.append([f"{label}_in", values.get("in", 0)])
        rows.append([f"{label}_out", values.get("out", 0)])
    for line_label, values in sorted(counter.per_line_counts.items()):
        rows.append([f"line:{line_label}:in", values.get("in", 0)])
        rows.append([f"line:{line_label}:out", values.get("out", 0)])
    rows.append(["frames_processed", counter._frame_count])
    try:
        with resolved.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerows(rows)
    except OSError as exc:
        raise FileHandlingError(f"Cannot write CSV export: {resolved}") from exc
    return resolved


def export_counter(
    counter: ObjectCounter, path: str | Path, format: str | None = None, **kwargs: Any
) -> Path:
    suffix = Path(path).suffix.lower()
    if format is None:
        format = "json" if suffix == ".json" else "csv" if suffix == ".csv" else None
    if format == "json":
        return export_counter_json(counter, path, **kwargs)
    if format == "csv":
        return export_counter_csv(counter, path, **kwargs)
    raise ValidationError("Export format must be 'json' or 'csv'")


# Aliases for likely public names.
LineCounter = ObjectCounter
Counter = ObjectCounter
AnalyticsCounter = ObjectCounter
CountingCounter = ObjectCounter
CrossingCounter = ObjectCounter
LineCrossingCounter = ObjectCounter
TrackCounter = ObjectCounter


def build_counter(*args: Any, **kwargs: Any) -> ObjectCounter:
    return ObjectCounter(*args, **kwargs)


def create_counter(*args: Any, **kwargs: Any) -> ObjectCounter:
    return ObjectCounter(*args, **kwargs)


def make_counter(*args: Any, **kwargs: Any) -> ObjectCounter:
    return ObjectCounter(*args, **kwargs)
