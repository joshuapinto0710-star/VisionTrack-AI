"""Deterministic synthetic counting tests.

These tests verify directional counting logic with known crossing events.
They do NOT represent real-world accuracy.
"""

from __future__ import annotations

from src.analytics.counter import CountingLine, ObjectCounter
from src.tracking.tracker import Track as TrackerTrack


def _make_track(track_id, label, x, y, w=10, h=10):
    box = (x, y, x + w, y + h)
    t = TrackerTrack(track_id=track_id, label=label)
    t.boxes.append(box)
    return t


def test_in_crossing_top_to_bottom():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    # Track moves from top (y=10) to bottom (y=90)
    t1 = _make_track(1, "person", 45, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 45, 90)
    t2.boxes = [(45, 90, 55, 100)]
    counter.process([t2])
    assert counter.in_count == 1
    assert counter.out_count == 0


def test_out_crossing_bottom_to_top():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    t1 = _make_track(1, "person", 45, 90)
    t1.boxes = [(45, 90, 55, 100)]
    counter.process([t1])
    t2 = _make_track(1, "person", 45, 10)
    counter.process([t2])
    assert counter.out_count == 1
    assert counter.in_count == 0


def test_no_crossing_parallel():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    t1 = _make_track(1, "person", 10, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 90, 10)
    t2.boxes = [(90, 10, 100, 20)]
    counter.process([t2])
    assert counter.total_crossings == 0


def test_no_crossing_approach_only():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    t1 = _make_track(1, "person", 45, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 45, 40)
    t2.boxes = [(45, 40, 55, 50)]
    counter.process([t2])
    assert counter.total_crossings == 0


def test_crossing_near_endpoint_excluded():
    # Line from x=20 to x=80. Crossing at x=5 should be excluded.
    line = CountingLine((20, 50), (80, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    t1 = _make_track(1, "person", 5, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 5, 90)
    t2.boxes = [(5, 90, 15, 100)]
    counter.process([t2])
    assert counter.total_crossings == 0


def test_multiple_objects_multiple_classes():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    # Object 1: person crosses in
    t1 = _make_track(1, "person", 45, 10)
    counter.process([t1])
    # Object 2: car crosses in
    t2 = _make_track(2, "car", 45, 10)
    t2.boxes = [(45, 10, 55, 20)]
    counter.process([t1, t2])
    # Move both to bottom
    t1b = _make_track(1, "person", 45, 90)
    t1b.boxes = [(45, 90, 55, 100)]
    t2b = _make_track(2, "car", 45, 90)
    t2b.boxes = [(45, 90, 55, 100)]
    counter.process([t1b, t2b])
    assert counter.in_count == 2
    assert counter.directional_counts["person"]["in"] == 1
    assert counter.directional_counts["car"]["in"] == 1


def test_no_duplicate_counting():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    t1 = _make_track(1, "person", 45, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 45, 90)
    t2.boxes = [(45, 90, 55, 100)]
    counter.process([t2])
    # Stay on bottom side
    t3 = _make_track(1, "person", 45, 95)
    t3.boxes = [(45, 95, 55, 105)]
    counter.process([t3])
    assert counter.in_count == 1


def test_bottom_to_top_direction():
    line = CountingLine((0, 50), (100, 50), in_side=-1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    # With in_side=-1, top-to-bottom is "out"
    t1 = _make_track(1, "person", 45, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 45, 90)
    t2.boxes = [(45, 90, 55, 100)]
    counter.process([t2])
    assert counter.out_count == 1
    assert counter.in_count == 0


def test_extension_crossing_excluded():
    # Diagonal line; crossing outside segment should be excluded
    line = CountingLine((40, 0), (60, 100), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    # Path crosses the infinite line but outside segment (x=10)
    t1 = _make_track(1, "person", 10, 10)
    counter.process([t1])
    t2 = _make_track(1, "person", 10, 90)
    t2.boxes = [(10, 90, 20, 100)]
    counter.process([t2])
    assert counter.total_crossings == 0


def test_unique_counting():
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, trajectory_limit=10)
    for i in range(5):
        t = _make_track(i + 1, "car", 45, 10)
        counter.process([t])
    assert counter.total_unique == 5
    assert counter.unique_counts["car"] == 5
