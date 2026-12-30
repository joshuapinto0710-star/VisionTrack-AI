"""Tests for ByteTrack tracking and tracked video annotation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from config.settings import Settings, TrackingSettings
from src.detection.detector import Detection
from src.exceptions import ConfigurationError, ProcessingError, ValidationError
from src.processing.video_processor import process_video
from src.tracking.tracker import Track, Tracker, annotate_tracked_frame
from tests.test_video_processor import make_capture, make_frame, make_writer


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


def make_detection(
    *,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 0,
    label: str = "person",
    confidence: float = 0.9,
) -> Detection:
    return Detection(
        class_id=class_id,
        label=label,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_tracker_initialization(settings: Settings) -> None:
    tracker = Tracker(settings)
    assert tracker.tracks == []
    assert tracker.is_closed is False
    tracker.close()
    assert tracker.is_closed is True


def test_tracker_persistent_ids_across_frames(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update(
        [
            make_detection(x1=10, y1=10, x2=50, y2=50),
            make_detection(x1=100, y1=100, x2=140, y2=140),
        ]
    )
    second = tracker.update(
        [
            make_detection(x1=12, y1=12, x2=52, y2=52),
            make_detection(x1=102, y1=102, x2=142, y2=142),
        ]
    )

    assert len(first) == 2
    assert len(second) == 2
    assert {track.track_id for track in first} == {track.track_id for track in second}


def test_tracker_low_score_detection_keeps_id(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update([make_detection(x1=10, y1=10, x2=50, y2=50, confidence=0.9)])
    second = tracker.update([make_detection(x1=12, y1=12, x2=52, y2=52, confidence=0.3)])

    assert len(first) == 1
    assert len(second) == 1
    assert first[0].track_id == second[0].track_id


def test_tracker_multiple_classes(settings: Settings) -> None:
    tracker = Tracker(settings)
    tracks = tracker.update(
        [
            make_detection(x1=10, y1=10, x2=40, y2=40, class_id=0, label="person"),
            make_detection(x1=80, y1=80, x2=120, y2=120, class_id=2, label="car"),
        ]
    )

    assert len(tracks) == 2
    assert {track.label for track in tracks} == {"person", "car"}


def test_tracker_empty_detections(settings: Settings) -> None:
    tracker = Tracker(settings)
    assert tracker.update([]) == []


def test_tracker_new_object_gets_new_id(settings: Settings) -> None:
    tracker = Tracker(settings)
    tracker.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    tracker.update(
        [
            make_detection(x1=12, y1=12, x2=42, y2=42),
            make_detection(x1=90, y1=90, x2=120, y2=120),
        ]
    )
    third = tracker.update(
        [
            make_detection(x1=14, y1=14, x2=44, y2=44),
            make_detection(x1=92, y1=92, x2=122, y2=122),
        ]
    )

    assert len(third) == 2
    assert len(tracker.tracks) >= 2


def test_tracker_temporary_lost_detection(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update(
        [
            make_detection(x1=10, y1=10, x2=40, y2=40),
            make_detection(x1=90, y1=90, x2=120, y2=120),
        ]
    )
    tracker.update([make_detection(x1=12, y1=12, x2=42, y2=42)])
    third = tracker.update(
        [
            make_detection(x1=14, y1=14, x2=44, y2=44),
            make_detection(x1=92, y1=92, x2=122, y2=122),
        ]
    )

    assert len(third) >= 1
    assert {track.track_id for track in third} & {track.track_id for track in first}


def test_tracker_invalid_configuration(tmp_path: Path) -> None:
    bad_settings = Settings(
        project_root=tmp_path,
        tracking=TrackingSettings(track_buffer=0),
    )
    with pytest.raises(ConfigurationError):
        Tracker(bad_settings)


def test_tracker_invalid_detections(settings: Settings) -> None:
    tracker = Tracker(settings)
    with pytest.raises(ValidationError):
        tracker.update("not-a-list")  # type: ignore[arg-type]


def test_tracker_update_error_is_wrapped(settings: Settings) -> None:
    tracker = Tracker(settings)
    tracker._byte_tracker.update = MagicMock(side_effect=RuntimeError("tracking crashed"))
    with pytest.raises(ProcessingError, match="tracking crashed"):
        tracker.update([make_detection(x1=1, y1=1, x2=10, y2=10)])


def test_tracker_context_manager(settings: Settings) -> None:
    with Tracker(settings) as tracker:
        assert tracker.is_closed is False
    assert tracker.is_closed is True


def test_tracker_close_prevents_updates(settings: Settings) -> None:
    tracker = Tracker(settings)
    tracker.close()
    with pytest.raises(ProcessingError):
        tracker.update([make_detection(x1=1, y1=1, x2=10, y2=10)])


def test_annotate_tracked_frame_draws_ids() -> None:
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    track = Track(track_id=7, label="person", boxes=[(5.0, 6.0, 40.0, 50.0)], confidence=0.8)
    annotated = annotate_tracked_frame(frame, [track])

    assert annotated.shape == frame.shape
    assert np.any(annotated != frame)


def test_process_video_tracking_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from config.settings import Settings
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

    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    writer = make_writer(monkeypatch, True)

    result = process_video(video_file, settings, detector=detector, tracking=True)

    assert result.tracking_enabled is True
    assert result.unique_tracks >= 1
    assert writer.write.call_count == 1


def test_process_video_detection_only_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from config.settings import Settings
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

    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)

    result = process_video(video_file, settings, detector=detector)

    assert result.tracking_enabled is False
    assert result.unique_tracks == 0


def test_tracker_stable_class_despite_occasional_misclassification(settings: Settings) -> None:
    tracker = Tracker(settings)
    tracker.update([make_detection(x1=10, y1=10, x2=40, y2=40, label="person", confidence=0.9)])
    tracker.update([make_detection(x1=12, y1=12, x2=42, y2=42, label="person", confidence=0.9)])
    tracker.update([make_detection(x1=14, y1=14, x2=44, y2=44, label="car", confidence=0.4)])
    tracks = tracker.update(
        [make_detection(x1=16, y1=16, x2=46, y2=46, label="person", confidence=0.9)]
    )

    assert len(tracks) == 1
    assert tracks[0].label == "person"


def test_tracker_temporary_missed_detection_recovers(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    tracker.update([])
    third = tracker.update([make_detection(x1=12, y1=12, x2=42, y2=42)])

    assert len(third) == 1
    assert third[0].track_id == first[0].track_id


def test_tracker_frame_rate_scales_lost_buffer(settings: Settings) -> None:
    fast = Tracker(settings, frame_rate=5)  # scaled lost buffer: 5 frames
    first = fast.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    for _ in range(6):  # more than the scaled buffer of 5 frames
        fast.update([])
    fast.update([make_detection(x1=12, y1=12, x2=42, y2=42)])  # new tentative track
    after = fast.update([make_detection(x1=12, y1=12, x2=42, y2=42)])
    assert first[0].track_id != after[0].track_id

    slow = Tracker(settings, frame_rate=30)
    first_slow = slow.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    for _ in range(6):  # inside the 30-frame buffer
        slow.update([])
    after_slow = slow.update([make_detection(x1=12, y1=12, x2=42, y2=42)])
    assert after_slow[0].track_id == first_slow[0].track_id


def test_tracker_frame_rate_for_25_fps_buffer(settings: Settings) -> None:
    tracker = Tracker(settings, frame_rate=25)
    assert tracker._byte_tracker.max_time_lost == 25
    tracker.close()
    # reset keeps the frame rate
    tracker2 = Tracker(settings, frame_rate=15)
    tracker2.reset()
    assert tracker2._byte_tracker.max_time_lost == 15


def test_tracker_invalid_frame_rate(settings: Settings) -> None:
    with pytest.raises(ConfigurationError):
        Tracker(settings, frame_rate=0)
    with pytest.raises(ConfigurationError):
        Tracker(settings, frame_rate=True)  # type: ignore[arg-type]


def test_tracker_new_object_at_new_position_gets_new_id(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    for _ in range(35):  # old track is removed after the buffer expires
        tracker.update([])
    tracker.update([make_detection(x1=300, y1=300, x2=340, y2=340)])  # new tentative track
    second = tracker.update([make_detection(x1=300, y1=300, x2=340, y2=340)])
    assert second[0].track_id != first[0].track_id
    assert second[0].track_id > first[0].track_id


def test_tracker_duplicate_detection_does_not_create_second_track(settings: Settings) -> None:
    tracker = Tracker(settings)
    first = tracker.update([make_detection(x1=10, y1=10, x2=40, y2=40)])
    second = tracker.update(
        [
            make_detection(x1=10, y1=10, x2=40, y2=40, confidence=0.9),
            make_detection(x1=11, y1=11, x2=41, y2=41, confidence=0.8),
        ]
    )
    assert first[0].track_id == second[0].track_id
    assert len(second) == 1
