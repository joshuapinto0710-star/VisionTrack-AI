"""Regression tests for borderline crossings, gaps, exports and multiple lines."""

from __future__ import annotations

import json
from pathlib import Path

from src.analytics.counter import (
    CountingLine,
    ObjectCounter,
    export_counter_csv,
    export_counter_json,
)
from src.tracking.tracker import Track


def _track(track_id: int, label: str, x: float, y: float, confidence: float = 0.85) -> Track:
    track = Track(track_id=track_id, label=label)
    track.boxes = [(x, y, x + 10.0, y + 10.0)]
    track.confidence = confidence
    track.hits = 1
    return track


def test_dead_zone_boundary_and_slow_crossing() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    # Centre starts just outside the dead zone (y=44.9 is 5.1 px above the line).
    counter.process([_track(1, "car", 40, 39.9)], frame_number=0)
    # Inside the dead zone: no count and the reference point is not updated.
    counter.process([_track(1, "car", 40, 42.0)], frame_number=1)
    counter.process([_track(1, "car", 40, 46.0)], frame_number=2)
    assert counter.total_crossings == 0
    # Cross to 5.1 px below the line: counts once using the last outside centre.
    counter.process([_track(1, "car", 40, 50.1)], frame_number=3)
    assert counter.total_crossings == 1
    event = counter.crossing_events[0]
    assert event["direction"] == "in"
    assert event["from"] == [45.0, 44.9]
    assert event["to"] == [45.0, 55.1]
    assert event["previous_frame"] == 0
    assert event["frame_gap"] == 3
    # Moving back inside the dead zone does not add another event.
    counter.process([_track(1, "car", 40, 47.0)], frame_number=4)
    assert counter.total_crossings == 1


def test_jitter_across_line_counts_each_real_side_change_only() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    ys = [10.0, 10.2, 9.8, 80.0, 80.2, 80.0, 10.0]
    for frame, y in enumerate(ys):
        counter.process([_track(2, "person", 40, y)], frame_number=frame)
    directions = [event["direction"] for event in counter.crossing_events]
    assert directions == ["in", "out"]
    assert counter.in_count == 1
    assert counter.out_count == 1


def test_interrupted_trajectory_with_large_gap_counts_once() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    counter.process([_track(3, "car", 40, 10)], frame_number=10, video="clip.mp4", fps=10.0)
    # Track disappears for 35 frames and reappears below the line.
    counter.process([_track(3, "car", 40, 90)], frame_number=45, video="clip.mp4", fps=10.0)
    assert counter.total_crossings == 1
    event = counter.crossing_events[0]
    assert event["source_frame"] == 45
    assert event["previous_frame"] == 10
    assert event["frame_gap"] == 35
    assert event["timestamp_seconds"] == 4.5
    assert event["direction"] == "in"


def test_track_reappearing_on_same_side_does_not_count() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    counter.process([_track(4, "car", 40, 10)], frame_number=0)
    counter.process([_track(4, "car", 40, 20)], frame_number=30)
    assert counter.total_crossings == 0


def test_multiple_counting_lines_track_each_line_independently() -> None:
    top = CountingLine((0, 50), (100, 50), name="top", in_side=1)
    bottom = CountingLine((0, 150), (100, 150), name="bottom", in_side=-1)
    counter = ObjectCounter(lines=[top, bottom], dead_zone=5.0)
    for frame, y in enumerate((10, 100, 200)):
        counter.process([_track(5, "car", 40, y)], frame_number=frame)
    assert counter.total_crossings == 2
    counts = counter.per_line_counts
    assert counts["top"]["in"] == 1
    assert counts["top"]["out"] == 0
    assert counts["bottom"]["in"] == 0
    assert counts["bottom"]["out"] == 1
    assert counts["top"]["by_class"]["car"]["total"] == 1
    events = counter.crossing_events
    assert [(e["line"]["name"], e["direction"], e["source_frame"]) for e in events] == [
        ("top", "in", 1),
        ("bottom", "out", 2),
    ]
    assert counter.counting_line is top
    payload = counter.to_dict()
    assert set(payload["per_line_counts"]) == {"top", "bottom"}
    assert len(payload["counting_lines"]) == 2


def test_multiple_lines_with_same_name_get_unique_labels() -> None:
    counter = ObjectCounter(
        lines=[
            CountingLine((0, 50), (100, 50)),
            CountingLine((0, 150), (100, 150)),
        ]
    )
    counter.process([_track(1, "car", 40, 10)], frame_number=0)
    counter.process([_track(1, "car", 40, 100)], frame_number=1)
    counter.process([_track(1, "car", 40, 200)], frame_number=2)
    assert set(counter.per_line_counts) == {"counting_line", "counting_line_2"}
    assert counter.total_crossings == 2


def test_duplicate_prevention_same_track_repeated_frames() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=0.0)
    counter.process([_track(6, "car", 40, 10)], frame_number=0)
    for frame in range(1, 6):
        counter.process([_track(6, "car", 40, 90)], frame_number=frame)
    assert counter.total_crossings == 1
    assert len(counter.crossing_events) == 1


def test_reset_clears_per_line_state() -> None:
    counter = ObjectCounter(
        lines=[
            CountingLine((0, 50), (100, 50), name="a"),
            CountingLine((0, 150), (100, 150), name="b"),
        ]
    )
    counter.process([_track(1, "car", 40, 10)], frame_number=0)
    counter.process([_track(1, "car", 40, 100)], frame_number=1)
    counter.reset()
    assert counter.total_crossings == 0
    assert counter.per_line_counts["a"]["in"] == 0
    # After reset, first sighting on the far side does not count.
    counter.process([_track(1, "car", 40, 200)], frame_number=2)
    assert counter.total_crossings == 0


def test_exports_include_event_frame_timestamp_track_class_direction(
    tmp_path: Path,
) -> None:
    import app

    line = CountingLine((0, 50), (100, 50), name="gate", in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    counter.process([_track(9, "truck", 40, 10, 0.77)], frame_number=20, video="v.mp4", fps=10.0)
    counter.process([_track(9, "truck", 40, 90, 0.77)], frame_number=25, video="v.mp4", fps=10.0)
    event = counter.crossing_events[0]

    csv_text = app.crossing_events_csv([event])
    header = csv_text.splitlines()[0].split(",")
    row = dict(zip(header, csv_text.splitlines()[1].split(","), strict=True))
    assert row["source_frame"] == "25"
    assert row["timestamp_seconds"] == "2.5"
    assert row["track_id"] == "9"
    assert row["label"] == "truck"
    assert row["direction"] == "in"
    assert row["line_x1"] == "0.0"
    assert row["line_y2"] == "50.0"

    json_path = export_counter_json(counter, tmp_path / "events.json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    saved = payload["crossing_events"][0]
    assert saved["source_frame"] == 25
    assert saved["track_id"] == 9
    assert saved["label"] == "truck"
    assert saved["direction"] == "in"
    assert payload["per_line_counts"]["gate"]["in"] == 1

    csv_path = export_counter_csv(counter, tmp_path / "summary.csv")
    summary_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert "line:gate:in,1" in summary_lines
    assert "truck_in,1" in summary_lines
