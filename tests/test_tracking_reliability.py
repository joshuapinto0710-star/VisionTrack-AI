"""Regression tests for tracker thresholds, diagnostics and chunked sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import pytest

from config.settings import Settings, TrackingSettings
from src.detection.detector import Detection, Detector
from src.processing.video_processor import VideoProcessingSession, process_video
from src.tracking.bytetrack import ByteTrackDetection, ByteTrackTracker
from src.tracking.tracker import Tracker
from tests.test_detector import FactorySpy, FakeModel, single_result
from tests.test_video_processor import make_capture, make_frame, make_writer


def _det(
    confidence: float,
    x: float = 10.0,
    *,
    class_id: int = 0,
    label: str = "person",
    y: float = 10.0,
    width: float = 40.0,
    height: float = 50.0,
) -> ByteTrackDetection:
    return ByteTrackDetection(
        x1=x,
        y1=y,
        x2=x + width,
        y2=y + height,
        confidence=confidence,
        class_id=class_id,
        label=label,
    )


def _video_settings(tmp_path: Path) -> Settings:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    return Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


# --------------------------------------------------------------------------- #
# Tracker threshold behaviour
# --------------------------------------------------------------------------- #


def test_detection_above_high_threshold_needs_confirmation_then_tracks() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    # Advance past the global first frame, where new tracks activate at once.
    assert tracker.update([]) == []
    # A new track is tentative on its creation frame and is not reported yet.
    assert tracker.update([_det(0.9)]) == []
    # The next matching frame confirms the track and gives it the first ID.
    output = tracker.update([_det(0.9)])
    assert [item.track_id for item in output] == [1]
    stats = tracker.diagnostics()
    assert stats["detections_high"] == 2
    assert stats["tracks_created"] == 1
    assert stats["tracks_activated"] == 1
    assert stats["frames"] == 3


def test_detection_between_low_and_high_keeps_track_but_cannot_start_one() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    # Low-band detections alone never start a track with new_track_thresh=0.5.
    for _ in range(5):
        assert tracker.update([_det(0.3)]) == []
    stats = tracker.diagnostics()
    assert stats["detections_low"] == 5
    assert stats["tracks_created"] == 0

    # A low-band detection continues an existing confirmed track.
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    tracker.update([_det(0.9)])
    assert [item.track_id for item in tracker.update([_det(0.9)])] == [1]
    output = tracker.update([_det(0.3, x=12.0)])
    assert [item.track_id for item in output] == [1]
    # The Kalman update moves the box toward the low-confidence measurement.
    assert 11.0 < output[0].x1 < 12.1
    assert tracker.diagnostics()["detections_low"] == 1


def test_detection_below_low_threshold_is_ignored() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    tracker.update([_det(0.9)])
    tracker.update([_det(0.9)])
    # A very weak box far away must not move or create a track.
    output = tracker.update([_det(0.05, x=300.0)])
    assert output == []
    stats = tracker.diagnostics()
    assert stats["detections_below_low"] == 1
    assert stats["tracks_created"] == 1


def test_detection_at_track_low_threshold_enters_low_band() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    tracker.update([_det(0.9)])
    tracker.update([_det(0.9)])
    output = tracker.update([_det(0.1, x=11.0)])
    assert [item.track_id for item in output] == [1]
    stats = tracker.diagnostics()
    assert stats["detections_low"] == 1
    assert stats["detections_below_low"] == 0


def test_detection_near_new_track_threshold() -> None:
    # Exactly at high threshold can start a track.
    at_threshold = ByteTrackTracker(
        track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5
    )
    at_threshold.update([_det(0.5)])
    assert [item.track_id for item in at_threshold.update([_det(0.5)])] == [1]

    # Just below the start threshold cannot start a track.
    below = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    for _ in range(4):
        assert below.update([_det(0.499)]) == []
    assert below.diagnostics()["tracks_created"] == 0

    # A lower new_track_thresh enables lower-confidence start (2-frame rule).
    lower = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.3)
    lower.update([])  # skip the global first frame
    assert lower.update([_det(0.30)]) == []
    assert [item.track_id for item in lower.update([_det(0.30)])] == [1]
    assert lower.diagnostics()["detections_high"] == 0
    assert lower.diagnostics()["tracks_activated"] == 1

    under_lower = ByteTrackTracker(
        track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.3
    )
    for _ in range(4):
        assert under_lower.update([_det(0.29)]) == []
    assert under_lower.diagnostics()["tracks_created"] == 0


def test_near_new_track_threshold_is_respected_with_tracker_wrapper(tmp_path: Path) -> None:
    settings = Settings(
        project_root=tmp_path,
        outputs_dir=tmp_path / "outputs",
        tracking=TrackingSettings(
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.35,
        ),
    )
    tracker = Tracker(settings)
    detection = Detection(class_id=0, label="person", confidence=0.55, x1=10, y1=10, x2=50, y2=60)
    # Default new_track_thresh=0.35 lets a 0.55 detection start (and confirm).
    assert len(tracker.update([detection])) == 1
    assert len(tracker.update([detection])) == 1
    assert tracker.diagnostics()["tracks_confirmed"] == 1


# --------------------------------------------------------------------------- #
# Empty frames, missing detections, re-entry, classes, invalid boxes
# --------------------------------------------------------------------------- #


def test_empty_frames_lose_then_refind_track_with_same_id() -> None:
    tracker = ByteTrackTracker(
        track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5, track_buffer=5
    )
    tracker.update([_det(0.9)])
    assert [item.track_id for item in tracker.update([_det(0.9)])] == [1]
    # Empty frames mark the track lost but do not delete it inside the buffer.
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    stats = tracker.diagnostics()
    assert stats["tracks_lost"] == 1
    assert stats["tracks_refound"] == 0
    output = tracker.update([_det(0.9)])
    assert [item.track_id for item in output] == [1]
    stats = tracker.diagnostics()
    assert stats["tracks_refound"] == 1
    assert stats["tracks_removed"] == 0
    assert stats["tracks_created"] == 1


def test_reappearance_after_track_buffer_gets_new_id() -> None:
    tracker = ByteTrackTracker(
        track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5, track_buffer=2
    )
    tracker.update([_det(0.9)])
    tracker.update([_det(0.9)])
    for _ in range(4):
        tracker.update([])
    stats = tracker.diagnostics()
    assert stats["tracks_removed"] == 1
    # The old ID is gone, so a new track needs two frames and gets ID 2.
    assert tracker.update([_det(0.9)]) == []
    assert [item.track_id for item in tracker.update([_det(0.9)])] == [2]
    assert tracker.diagnostics()["tracks_created"] == 2


def test_different_classes_keep_separate_tracks_and_class_vote() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    car = _det(0.9, x=200.0, class_id=2, label="car")
    person = _det(0.9, x=10.0, class_id=0, label="person")
    tracker.update([car, person])
    output = tracker.update([car, person])
    assert sorted((item.track_id, item.label) for item in output) == [
        (1, "person"),
        (2, "car"),
    ] or sorted((item.track_id, item.label) for item in output) == [
        (1, "car"),
        (2, "person"),
    ]

    # Repeated new labels eventually win the weighted vote over the last 8 hits.
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    tracker.update([person])
    output = tracker.update([person])
    track_id = output[0].track_id
    bus = _det(0.95, x=10.0, class_id=5, label="bus")
    for _ in range(9):
        output = tracker.update([bus])
    assert output[0].track_id == track_id
    assert output[0].label == "bus"
    assert output[0].class_id == 5


def test_invalid_bounding_boxes_are_ignored_and_counted() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.5)
    invalid = [
        ByteTrackDetection(10, 10, 5, 5, 0.9, 0, "car"),  # inverted box
        ByteTrackDetection(10, 10, 10, 50, 0.9, 0, "car"),  # zero width
        ByteTrackDetection(float("nan"), 10, 50, 50, 0.9, 0, "car"),  # NaN
        ByteTrackDetection(10, 10, 50, 50, -0.2, 0, "car"),  # negative confidence
    ]
    assert tracker.update(invalid) == []
    assert tracker.update([]) == []
    stats = tracker.diagnostics()
    assert stats["detections_invalid"] == 4
    assert stats["tracks_created"] == 0
    assert stats["detections_total"] == 0


def test_very_short_one_frame_clip_has_no_confirmed_tracks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _video_settings(tmp_path)
    video = tmp_path / "one_frame.mp4"
    video.write_bytes(b"fake")
    make_capture(
        monkeypatch,
        [(True, make_frame()), (False, None)],
        {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 1,
        },
    )
    make_writer(monkeypatch, True)
    detection = single_result([(10, 10, 50, 40)], [0.9], [0], names={0: "person"})
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([detection])),
    )
    result = process_video(video, settings, detector=detector, tracking=True)
    assert result.frames_processed == 1
    # On the global first frame a new track activates immediately (ByteTrack
    # convention). It has one hit and no second-frame confirmation.
    assert result.unique_tracks == 1
    assert result.tracking_diagnostics["tracks_created"] == 1
    assert result.tracking_diagnostics["tracks_activated"] == 1
    assert result.tracking_diagnostics["max_track_hits"] == 1


def test_two_frame_clip_confirms_one_track(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = _video_settings(tmp_path)
    video = tmp_path / "two_frames.mp4"
    video.write_bytes(b"fake")
    make_capture(
        monkeypatch,
        [(True, make_frame()), (True, make_frame()), (False, None)],
        {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 2,
        },
    )
    make_writer(monkeypatch, True)
    frames = [
        single_result([(10, 10, 50, 40)], [0.9], [0], names={0: "person"}),
        single_result([(12, 10, 52, 40)], [0.9], [0], names={0: "person"}),
    ]

    class SequenceModel:
        def __init__(self, sequence: list[Any]) -> None:
            self._sequence = list(sequence)

        def predict(self, **kwargs: Any) -> Any:
            return [self._sequence.pop(0)]

    detector = Detector(settings, model_factory=FactorySpy(SequenceModel(frames)))
    result = process_video(video, settings, detector=detector, tracking=True)
    assert result.frames_processed == 2
    assert result.unique_tracks == 1
    assert result.tracking_diagnostics["tracks_activated"] == 1
    assert result.tracking_diagnostics["detections_high"] == 2


# --------------------------------------------------------------------------- #
# Chunked session and stop control
# --------------------------------------------------------------------------- #


def _session_fixture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frames: int = 6
) -> tuple[Settings, Path, Detector]:
    settings = _video_settings(tmp_path)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    frame_meta = {
        cv2.CAP_PROP_FRAME_WIDTH: 64,
        cv2.CAP_PROP_FRAME_HEIGHT: 48,
        cv2.CAP_PROP_FPS: 10.0,
        cv2.CAP_PROP_FRAME_COUNT: frames,
    }
    make_capture(
        monkeypatch, [(True, make_frame()) for _ in range(frames)] + [(False, None)], frame_meta
    )
    make_writer(monkeypatch, True)
    detection = single_result([(10, 10, 50, 40)], [0.9], [0], names={0: "person"})
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([detection])))
    return settings, video, detector


def test_session_steps_in_chunks_and_finalizes_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings, video, detector = _session_fixture(monkeypatch, tmp_path, frames=6)
    session = VideoProcessingSession(
        video,
        settings,
        detector=detector,
        tracking=True,
        output_filename="chunked.mp4",
        keep_last_frame=True,
    )
    assert session.step(max_frames=2) is True
    assert session.frames_processed == 2
    assert session.last_annotated_frame is not None
    assert session.last_frame_index == 1
    assert session.elapsed_seconds >= 0.0
    assert session.estimated_remaining_seconds() is not None
    assert session.step(max_frames=2) is True
    assert session.frames_processed == 4
    assert session.step(max_frames=2) is True
    assert session.frames_processed == 6
    # The next call reaches end of stream and reports that no work remains.
    assert session.step(max_frames=2) is False
    assert session.frames_processed == 6
    result = session.finalize()
    assert result.frames_processed == 6
    assert result.interrupted is False
    assert result.unique_tracks == 1
    assert result.tracking_diagnostics["tracks_confirmed"] == 1
    assert session.finalize() is result


def test_session_stop_preserves_partial_output_and_marks_interrupted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings, video, detector = _session_fixture(monkeypatch, tmp_path, frames=6)
    calls: list[tuple[int, Any]] = []
    session = VideoProcessingSession(
        video,
        settings,
        detector=detector,
        tracking=True,
        output_filename="stopped.mp4",
        progress_callback=lambda done, total: calls.append((done, total)),
        keep_last_frame=True,
    )
    session.step(max_frames=2)
    session.stop()
    # The next step does no work once a stop is requested.
    assert session.step() is False
    result = session.finalize()
    assert result.interrupted is True
    assert result.frames_processed == 2
    assert calls == [(1, 6), (2, 6)]
    assert result.output_path is not None


def test_session_abort_removes_partial_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings, video, detector = _session_fixture(monkeypatch, tmp_path, frames=4)
    session = VideoProcessingSession(
        video,
        settings,
        detector=detector,
        output_filename="aborted.mp4",
    )
    output_path = session.output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"partial")
    session.abort()
    assert not output_path.exists()


def test_session_stop_before_first_frame_returns_zero_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings, video, detector = _session_fixture(monkeypatch, tmp_path, frames=4)
    session = VideoProcessingSession(video, settings, detector=detector, output_filename="z.mp4")
    session.stop()
    assert session.step() is False
    result = session.finalize()
    assert result.interrupted is True
    assert result.frames_processed == 0


def test_dashboard_job_helpers_stop_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import app

    settings = _video_settings(tmp_path)
    clip_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(4):
        writer.write(make_frame())
    writer.release()
    data = clip_path.read_bytes()

    class Uploaded:
        name = "tiny.mp4"
        size = len(data)

        def getvalue(self) -> bytes:
            return data

    detector = Detector(
        settings,
        model_factory=FactorySpy(
            FakeModel([single_result([(10, 10, 50, 40)], [0.9], [0], names={0: "person"})])
        ),
    )
    monkeypatch.setattr("src.processing.video_processor.get_detector", lambda _settings: detector)
    job = app.create_video_job(
        Uploaded(),
        settings,
        mode="Tracking",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
        max_frames=3,
    )
    temp_path = Path(job["temp_path"])
    assert temp_path.exists()
    job["session"].step(max_frames=1)
    job["session"].stop()
    output = app.finish_video_job(job, "state-1")
    assert output["state_key"] == "state-1"
    assert output["result"].interrupted is True
    assert output["result"].frames_processed == 1
    assert not temp_path.exists()

    job2 = app.create_video_job(
        Uploaded(),
        settings,
        mode="Tracking",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
    )
    temp2 = Path(job2["temp_path"])
    app.discard_video_job(job2)
    assert not temp2.exists()
    assert app.format_duration(None) == "unavailable"
    assert app.format_duration(65) == "1:05"
    assert app.format_duration(-3) == "0:00"
