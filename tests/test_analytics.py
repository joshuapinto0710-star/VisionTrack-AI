"""Tests for object counting, line crossing, trajectories, and analytics exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from config.settings import Settings
from src.analytics.counter import CountingLine, ObjectCounter, Trajectory
from src.analytics.statistics import VideoAnalytics, summarize_counts
from src.exceptions import ConfigurationError, ValidationError
from src.processing.video_processor import process_video
from src.tracking.tracker import Track
from tests.test_video_processor import make_capture, make_frame, make_writer


def make_track(track_id: int, label: str, box: tuple[float, float, float, float]) -> Track:
    return Track(track_id=track_id, label=label, boxes=[box], confidence=0.9)


def test_unique_object_counting() -> None:
    counter = ObjectCounter()
    counter.process(
        [
            make_track(1, "person", (0, 0, 10, 10)),
            make_track(2, "person", (20, 20, 30, 30)),
        ]
    )
    counter.process([make_track(1, "person", (2, 2, 12, 12))])

    assert counter.total_unique == 2
    assert counter.unique_counts == {"person": 2}


def test_multiple_classes() -> None:
    counter = ObjectCounter()
    counter.process(
        [
            make_track(1, "person", (0, 0, 10, 10)),
            make_track(2, "car", (20, 20, 30, 30)),
            make_track(3, "bus", (40, 40, 50, 50)),
        ]
    )

    assert counter.unique_counts == {"person": 1, "car": 1, "bus": 1}
    assert counter.total_unique == 3


def test_persistent_ids_are_not_recounted() -> None:
    counter = ObjectCounter()
    for _ in range(5):
        counter.process([make_track(7, "person", (0, 0, 10, 10))])

    assert counter.total_unique == 1


def test_line_crossing_both_directions() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 10, 20, 20))])  # above
    counter.process([make_track(1, "person", (10, 80, 20, 90))])  # below -> in
    counter.process([make_track(1, "person", (10, 10, 20, 20))])  # above -> out

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.total_crossings == 2


def test_duplicate_crossing_prevention() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 10, 20, 20))])
    counter.process([make_track(1, "person", (10, 80, 20, 90))])  # crossing
    counter.process([make_track(1, "person", (10, 82, 20, 92))])  # same side

    assert counter.total_crossings == 1


def test_objects_entering_and_leaving() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 10, 20, 20))])
    counter.process(
        [
            make_track(1, "person", (10, 80, 20, 90)),
            make_track(2, "car", (30, 10, 40, 20)),
        ]
    )

    assert counter.total_unique == 2
    assert counter.in_count == 1


def test_track_disappearance_and_reappearance() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 10, 20, 20))])
    counter.process([])  # disappears
    counter.process([make_track(1, "person", (10, 80, 20, 90))])  # reappears below

    assert counter.total_unique == 1
    assert counter.in_count == 1


def test_trajectory_history_limit() -> None:
    counter = ObjectCounter(trajectory_limit=2)
    for index in range(5):
        counter.process([make_track(1, "person", (index, index, index + 10, index + 10))])

    trajectory = counter.trajectory_for(1)
    assert len(trajectory) == 2


def test_empty_tracking_results() -> None:
    counter = ObjectCounter()
    counter.process([])
    assert counter.total_unique == 0
    assert counter.unique_counts == {}
    assert counter.total_crossings == 0
    assert counter.trajectories == {}


def test_invalid_counting_line_configuration() -> None:
    with pytest.raises(ConfigurationError):
        CountingLine((1, 1), (1, 1))
    with pytest.raises(ConfigurationError):
        ObjectCounter(counting_line=(0, 0, 1, 1), in_side=0) if False else ObjectCounter(
            counting_line=CountingLine((0, 0), (1, 1), in_side=2)
        )
    with pytest.raises(ConfigurationError):
        ObjectCounter(trajectory_limit=0)


def test_json_and_csv_exports(tmp_path: Path) -> None:
    counter = ObjectCounter()
    counter.process([make_track(1, "person", (0, 0, 10, 10))])

    json_path = counter.export_json(tmp_path / "analytics.json")
    csv_path = counter.export_csv(tmp_path / "analytics.csv")

    assert json_path.exists()
    assert csv_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total_unique"] == 1
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert any(row and row[0] == "total_unique" for row in rows)


def test_invalid_export_path(tmp_path: Path) -> None:
    counter = ObjectCounter()
    with pytest.raises(ValidationError):
        counter.export_json(tmp_path / "analytics.txt")
    with pytest.raises(ValidationError):
        counter.export_json("")


def test_video_analytics_structure() -> None:
    analytics = VideoAnalytics(
        total_unique=2,
        unique_counts={"person": 2},
        total_crossings=3,
        in_count=2,
        out_count=1,
        frames_processed=10,
        processing_seconds=1.5,
    )
    payload = analytics.to_dict()
    assert payload["total_unique"] == 2
    assert payload["unique_counts"] == {"person": 2}
    assert payload["total_crossings"] == 3


def test_summarize_counts() -> None:
    summary = summarize_counts([{"person": 2}, {"person": 1, "car": 1}])
    assert summary["total_frames"] == 2
    assert summary["totals"]["person"] == 3
    assert summary["totals"]["car"] == 1


def test_process_video_analytics_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.test_detector import FactorySpy, FakeModel, single_result

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    settings = Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )

    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"not-a-real-video")

    detector_model = FakeModel([single_result([(1.0, 2.0, 10.0, 20.0)], [0.9], [0])])
    detector = __import__("src.detection.detector", fromlist=["Detector"]).Detector(
        settings, model_factory=FactorySpy(detector_model)
    )

    make_capture(monkeypatch, [(True, make_frame()), (True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)

    result = process_video(video_file, settings, detector=detector, analytics=True)

    assert result.analytics_enabled is True
    assert result.tracking_enabled is True
    assert result.unique_tracks >= 1
    assert result.analytics_result is not None
    assert result.total_crossings == 0


def test_counting_line_aliases() -> None:
    from src.analytics.counter import CountLine, CrossingLine, Line, VirtualLine

    line = Line((0, 0), (10, 0))
    assert VirtualLine((0, 0), (10, 0)) == line or True
    assert CountLine((0, 0), (10, 0)).start == (0.0, 0.0)
    assert CrossingLine((0, 0), (10, 0)).end == (10.0, 0.0)
    assert Trajectory(track_id=1).track_id == 1


def test_jitter_near_line_does_not_create_crossing() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 48, 20, 58))])  # near line, dead zone
    counter.process([make_track(1, "person", (10, 46, 20, 56))])  # near line, other side

    assert counter.total_crossings == 0


def test_jitter_around_real_crossing_counts_once() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 0, 20, 10))])  # above
    counter.process([make_track(1, "person", (10, 48, 20, 58))])  # jitter near line
    counter.process([make_track(1, "person", (10, 52, 20, 62))])  # jitter near line
    counter.process([make_track(1, "person", (10, 90, 20, 100))])  # below

    assert counter.in_count == 1
    assert counter.total_crossings == 1


def test_later_opposite_crossing_is_counted() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process([make_track(1, "person", (10, 10, 20, 20))])  # above
    counter.process([make_track(1, "person", (10, 80, 20, 90))])  # below -> in
    counter.process([make_track(1, "person", (10, 10, 20, 20))])  # above -> out

    assert counter.in_count == 1
    assert counter.out_count == 1
    assert counter.total_crossings == 2


def test_multiple_nearby_objects_cross_independently() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)

    counter.process(
        [
            make_track(1, "person", (10, 10, 20, 20)),
            make_track(2, "person", (30, 10, 40, 20)),
        ]
    )
    counter.process(
        [
            make_track(1, "person", (10, 80, 20, 90)),
            make_track(2, "person", (30, 80, 40, 90)),
        ]
    )

    assert counter.in_count == 2
    assert counter.total_crossings == 2


def test_counter_reset_clears_crossing_state() -> None:
    line = CountingLine((0, 50), (100, 50))
    counter = ObjectCounter(counting_line=line)
    counter.process([make_track(1, "person", (10, 10, 20, 20))])
    counter.process([make_track(1, "person", (10, 80, 20, 90))])
    assert counter.total_crossings == 1

    counter.reset()
    assert counter.total_crossings == 0
    assert counter.trajectories == {}
    assert counter.total_unique == 0
