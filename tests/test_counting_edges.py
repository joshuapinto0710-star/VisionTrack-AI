"""Edge-case tests for line-crossing counting with the ObjectCounter."""

from __future__ import annotations

from src.analytics.counter import CountingLine, ObjectCounter
from src.exceptions import ConfigurationError, ValidationError
from src.tracking.tracker import Track


def make_track(
    track_id: int, label: str, center_x: float, center_y: float, size: float = 10.0
) -> Track:
    half = size / 2.0
    return Track(
        track_id=track_id,
        label=label,
        boxes=[(center_x - half, center_y - half, center_x + half, center_y + half)],
        confidence=0.9,
    )


def test_crossing_outside_line_segment_is_not_counted() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 150, 10)])
    counter.process([make_track(1, "person", 150, 90)])

    assert counter.total_crossings == 0
    assert counter.in_count == 0


def test_crossing_inside_line_segment_is_counted_once() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 150, 10)])  # outside, above
    counter.process([make_track(1, "person", 150, 90)])  # outside, below -> no count
    counter.process([make_track(1, "person", 50, 90)])  # moves inside on the same side
    counter.process([make_track(1, "person", 50, 10)])  # inside, below -> above -> out
    counter.process([make_track(1, "person", 50, 90)])  # inside, above -> below -> in

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.total_crossings == 2


def test_crossing_at_segment_endpoint_is_counted() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 100, 10)])
    counter.process([make_track(1, "person", 100, 90)])

    assert counter.in_count == 1


def test_counting_line_crosses_respects_segment_limits() -> None:
    line = CountingLine((0, 50), (100, 50))

    assert line.crosses((150, 10), (150, 90)) == (False, None)
    assert line.crosses((50, 10), (50, 90)) == (True, "in")
    assert line.crosses((50, 90), (50, 10)) == (True, "out")


def test_object_stopping_on_line_and_continuing_counts_once() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "car", 50, 20)])
    for _ in range(3):
        counter.process([make_track(1, "car", 50, 50)])  # stopped on the line
    counter.process([make_track(1, "person", 50, 80)])

    assert counter.in_count == 1
    assert counter.total_crossings == 1


def test_object_stopping_on_line_and_returning_does_not_count() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "car", 50, 20)])
    counter.process([make_track(1, "car", 50, 50)])
    counter.process([make_track(1, "car", 50, 20)])

    assert counter.total_crossings == 0


def test_object_moving_along_line_does_not_count() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    for x in (10, 30, 50, 70, 90):
        counter.process([make_track(1, "person", x, 50)])  # on the line
    for x in (90, 70, 50, 30, 10):
        counter.process([make_track(1, "person", x, 46)])  # inside the dead zone
    for x in (10, 30, 50, 70, 90):
        counter.process([make_track(1, "person", x, 44)])  # parallel just above the line

    assert counter.total_crossings == 0


def test_reversing_direction_counts_each_crossing() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    for y in (20, 80, 20, 80):
        counter.process([make_track(1, "person", 50, y)])

    assert counter.in_count == 2
    assert counter.out_count == 1
    assert counter.total_crossings == 3


def test_in_side_minus_one_flips_in_and_out() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=-1)
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 50, 20)])
    counter.process([make_track(1, "person", 50, 80)])

    assert counter.out_count == 1
    assert counter.in_count == 0


def test_different_classes_are_counted_per_class_and_direction() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process(
        [
            make_track(1, "person", 20, 20),
            make_track(2, "car", 60, 80),
        ]
    )
    counter.process(
        [
            make_track(1, "person", 20, 80),
            make_track(2, "car", 60, 20),
        ]
    )

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.directional_counts["person"] == {"in": 1, "out": 0, "total": 1}
    assert counter.directional_counts["car"] == {"in": 0, "out": 1, "total": 1}


def test_simultaneous_opposite_crossings_in_same_frame() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 20, 20), make_track(2, "person", 60, 80)])
    counter.process([make_track(1, "person", 20, 80), make_track(2, "person", 60, 20)])

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.total_crossings == 2


def test_track_first_seen_on_far_side_does_not_count() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 50, 80)])
    counter.process([make_track(1, "person", 50, 20)])

    assert counter.in_count == 0
    assert counter.out_count == 1


def test_new_track_id_after_disappearance_counts_again() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", 50, 20)])
    counter.process([make_track(1, "person", 50, 80)])
    counter.process([])  # track disappears
    counter.process([make_track(2, "person", 50, 20)])
    counter.process([make_track(2, "person", 50, 80)])

    assert counter.in_count == 2
    assert counter.total_unique == 2


def test_dead_zone_zero_counts_side_changes() -> None:
    line = CountingLine((0, 50), (100, 50), dead_zone=0)
    counter = ObjectCounter(counting_line=line, dead_zone=0)

    counter.process([make_track(1, "person", 50, 20)])
    counter.process([make_track(1, "person", 50, 80)])

    assert counter.in_count == 1


def test_invalid_in_side_rejected() -> None:
    try:
        CountingLine((0, 50), (100, 50), in_side=0)
    except ConfigurationError:
        pass
    else:  # pragma: no cover - guard
        raise AssertionError("in_side=0 must be rejected")

    counter = ObjectCounter(counting_line=(0, 50, 100, 50))
    try:
        counter.process("not-tracks")  # type: ignore[arg-type]
    except ValidationError:
        pass
    else:  # pragma: no cover - guard
        raise AssertionError("invalid tracks must be rejected")
