"""Tests for release-candidate improvements.

Covers counting-event provenance, target-class filtering, pipeline progress,
segments and interruption, counting line geometry and dashboard helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config.settings import Settings
from src.analytics.counter import CountingLine, ObjectCounter
from src.detection.detector import Detection, Detector
from src.exceptions import ConfigurationError
from src.processing.performance import apply_preset
from src.tracking.tracker import Track as TrackerTrack
from tests.test_detector import FactorySpy, FakeModel, make_settings, single_result


def _track(track_id: int, label: str, x: float, y: float, confidence: float = 0.9) -> TrackerTrack:
    track = TrackerTrack(track_id=track_id, label=label)
    track.boxes.append((x, y, x + 10, y + 10))
    track.confidence = confidence
    track.hits = 1
    return track


def _move(track_id: int, label: str, x: float, y: float, **kwargs: Any) -> TrackerTrack:
    track = _track(track_id, label, x, y, **kwargs)
    track.boxes = [(x, y, x + 10, y + 10)]
    return track


# --------------------------------------------------------------------------- #
# Counting event provenance and dead-zone reference point
# --------------------------------------------------------------------------- #


def test_crossing_event_uses_last_outside_center_and_records_context() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line, dead_zone=5.0)
    counter.process([_track(7, "car", 40, 100)], frame_number=10, video="v.mp4", fps=10.0)
    # Inside the dead zone: no side change and no update of the reference centre.
    counter.process([_move(7, "car", 40, 46)], frame_number=11, video="v.mp4", fps=10.0)
    # Clear crossing below -> above.
    counter.process([_move(7, "car", 40, 30)], frame_number=12, video="v.mp4", fps=10.0)

    assert counter.total_crossings == 1
    event = counter.crossing_events[0]
    assert event["direction"] == "out"
    assert event["video"] == "v.mp4"
    assert event["track_id"] == 7
    assert event["label"] == "car"
    assert event["source_frame"] == 12
    assert event["previous_frame"] == 10
    assert event["frame_gap"] == 2
    assert event["timestamp_seconds"] == pytest.approx(1.2)
    assert event["confidence"] == pytest.approx(0.9)
    assert event["line"]["start"] == [0.0, 50.0]
    assert event["line"]["end"] == [100.0, 50.0]
    # The reference point must be the last outside-dead-zone centre (y=105), not the
    # dead-zone centre (y=51).
    assert event["from"] == [45.0, 105.0]
    assert event["to"] == [45.0, 35.0]


def test_crossing_events_are_serialized() -> None:
    line = CountingLine((0, 50), (100, 50), in_side=1)
    counter = ObjectCounter(counting_line=line)
    counter.process([_track(1, "person", 40, 10)], frame_number=0)
    counter.process([_move(1, "person", 40, 90)], frame_number=1)
    payload = counter.to_dict()
    assert len(payload["crossing_events"]) == 1
    assert payload["crossing_events"][0]["direction"] == "in"
    assert payload["crossing_events"][0]["source_frame"] == 1


def test_vertical_and_diagonal_lines_count_within_segment() -> None:
    for line, first, second in (
        (CountingLine((50, 0), (50, 100), in_side=1), (10, 40), (90, 40)),
        (CountingLine((0, 0), (100, 100), in_side=1), (10, 90), (90, 10)),
    ):
        counter = ObjectCounter(counting_line=line)
        counter.process([_track(1, "car", first[0], first[1])])
        counter.process([_move(1, "car", second[0], second[1])])
        assert counter.total_crossings == 1


def test_crossing_outside_segment_is_ignored_for_vertical_and_diagonal() -> None:
    for line, first, second in (
        (CountingLine((50, 0), (50, 100), in_side=1), (120, 150), (30, 150)),
        (CountingLine((0, 0), (100, 100), in_side=1), (310, 390), (390, 310)),
    ):
        counter = ObjectCounter(counting_line=line)
        counter.process([_track(1, "car", first[0], first[1])])
        counter.process([_move(1, "car", second[0], second[1])])
        assert counter.total_crossings == 0


# --------------------------------------------------------------------------- #
# Target-class filtering and settings
# --------------------------------------------------------------------------- #


def test_rfdetr_target_class_filter_keeps_selected_classes(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, target_classes=("person", "car"))
    detections = single_result(
        boxes=[(1, 1, 20, 20), (30, 30, 50, 50), (60, 60, 80, 80)],
        confidences=[0.9, 0.8, 0.7],
        classes=[0, 2, 5],  # person, car, bus
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([detections])))
    result = detector.detect(__import__("numpy").zeros((100, 100, 3), dtype="uint8"))
    assert {d.label for d in result.detections} == {"person", "car"}


def test_rfdetr_empty_target_classes_keeps_all_classes(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detections = single_result(
        boxes=[(1, 1, 20, 20), (30, 30, 50, 50), (60, 60, 80, 80)],
        confidences=[0.9, 0.8, 0.7],
        classes=[0, 2, 5],
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([detections])))
    result = detector.detect(__import__("numpy").zeros((100, 100, 3), dtype="uint8"))
    assert {d.label for d in result.detections} == {"person", "car", "bus"}


def test_settings_parses_target_classes_from_environment() -> None:
    settings = Settings.from_env({"VT_TARGET_CLASSES": "Person, car ,bus"})
    assert settings.target_classes == ("person", "car", "bus")


def test_settings_rejects_blank_target_class() -> None:
    with pytest.raises(ConfigurationError):
        Settings(target_classes=("  ",)).validate()


def test_tracker_starts_track_below_new_track_thresh(tmp_path: Path) -> None:
    from src.tracking.tracker import Tracker

    settings = Settings(project_root=tmp_path, outputs_dir=tmp_path / "outputs")
    tracker = Tracker(settings)
    # Default new_track_thresh is 0.35 and track_high_thresh is 0.5. A 0.55
    # detection must be able to start a track.
    tracks = tracker.update(
        [
            Detection(
                class_id=0,
                label="person",
                confidence=0.55,
                x1=10,
                y1=10,
                x2=50,
                y2=50,
            )
        ]
    )
    assert len(tracks) == 1
    assert tracks[0].label == "person"


def test_preset_changes_thresholds_without_changing_classes(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, target_classes=("person",))
    accuracy = apply_preset(settings, "accuracy")
    speed = apply_preset(settings, "speed")
    assert accuracy.target_classes == ("person",)
    assert speed.target_classes == ("person",)
    assert accuracy.confidence_threshold < speed.confidence_threshold
    assert accuracy.tracking.track_buffer > speed.tracking.track_buffer


# --------------------------------------------------------------------------- #
# Pipeline progress, segments and interruption
# --------------------------------------------------------------------------- #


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


def _video_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"not-a-real-video")
    return path


def test_process_video_reports_progress_and_respects_max_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tests.test_video_processor import make_capture, make_frame, make_writer

    settings = _video_settings(tmp_path)
    video = _video_file(tmp_path)
    calls: list[tuple[int, Any]] = []
    import cv2

    from src.processing.video_processor import process_video

    frame_meta = {
        cv2.CAP_PROP_FRAME_WIDTH: 64,
        cv2.CAP_PROP_FRAME_HEIGHT: 48,
        cv2.CAP_PROP_FPS: 10.0,
        cv2.CAP_PROP_FRAME_COUNT: 5,
    }
    make_capture(
        monkeypatch,
        [(True, make_frame()) for _ in range(5)] + [(False, None)],
        frame_meta,
    )
    make_writer(monkeypatch, True)
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([single_result([], [], [])])),
    )
    result = process_video(
        video,
        settings,
        detector=detector,
        progress_callback=lambda done, total: calls.append((done, total)),
        max_frames=2,
    )
    assert result.frames_processed == 2
    assert calls == [(1, 2), (2, 2)]
    assert result.interrupted is False
    assert result.max_active_tracks == 0


def test_process_video_interrupt_returns_partial_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import cv2

    from src.processing.video_processor import process_video
    from tests.test_video_processor import make_capture, make_frame, make_writer

    settings = _video_settings(tmp_path)
    video = _video_file(tmp_path)
    make_capture(
        monkeypatch,
        [(True, make_frame()) for _ in range(5)] + [(False, None)],
        {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 5,
        },
    )
    make_writer(monkeypatch, True)
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([single_result([], [], [])])),
    )
    state = {"frames": 0}

    def on_progress(done: int, _total: Any) -> None:
        state["frames"] = done

    result = process_video(
        video,
        settings,
        detector=detector,
        progress_callback=on_progress,
        interrupt_event=lambda: state["frames"] >= 1,
    )
    assert result.interrupted is True
    assert result.frames_processed == 1


def test_process_video_start_frame_skips_leading_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import cv2

    from src.processing.video_processor import process_video
    from tests.test_video_processor import make_capture, make_frame, make_writer

    settings = _video_settings(tmp_path)
    video = _video_file(tmp_path)
    make_capture(
        monkeypatch,
        [(True, make_frame()) for _ in range(3)] + [(False, None)],
        {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 5,
        },
    )
    make_writer(monkeypatch, True)
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([single_result([], [], [])])),
    )
    result = process_video(video, settings, detector=detector, start_frame=2)
    assert result.started_from_frame == 2
    assert result.frames_processed == 3


def test_process_video_exposes_crossing_event_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import cv2

    from src.processing.video_processor import process_video
    from tests.test_video_processor import make_capture, make_frame, make_writer

    settings = _video_settings(tmp_path)
    video = _video_file(tmp_path)
    make_capture(
        monkeypatch,
        [(True, make_frame()) for _ in range(2)] + [(False, None)],
        {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_COUNT: 2,
        },
    )
    make_writer(monkeypatch, True)
    # Person moves from top to bottom between frames across the middle line (y=24).
    detections = [
        single_result([(0, 0, 60, 30)], [0.9], [0], names={0: "person"}),
        single_result([(0, 18, 60, 48)], [0.9], [0], names={0: "person"}),
    ]

    class SequenceModel:
        def __init__(self, sequence: list[Any]) -> None:
            self._sequence = list(sequence)

        def predict(self, **kwargs: Any) -> Any:
            return [self._sequence.pop(0)]

    detector = Detector(settings, model_factory=FactorySpy(SequenceModel(detections)))
    result = process_video(
        video,
        settings,
        detector=detector,
        tracking=True,
        analytics=True,
        counting_line=CountingLine((0, 24), (64, 24), in_side=1),
    )
    assert result.frames_processed == 2
    assert result.total_crossings == 1
    assert len(result.crossing_events) == 1
    event = result.crossing_events[0]
    assert event["direction"] == "in"
    assert event["video"] == "sample.mp4"
    assert event["source_frame"] == 1
    assert event["timestamp_seconds"] == pytest.approx(0.1)
    assert event["line"]["start"] == [0.0, 24.0]
    assert result.max_active_tracks >= 1


# --------------------------------------------------------------------------- #
# Dashboard helpers
# --------------------------------------------------------------------------- #


def test_annotation_generator_records_quality_control_and_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    from src.annotation.generator import generate_annotations_from_video
    from tests.test_video_processor import make_capture, make_frame

    settings = _video_settings(tmp_path)
    video = _video_file(tmp_path)
    make_capture(
        monkeypatch,
        [(True, make_frame()) for _ in range(2)] + [(False, None)],
    )
    detections = [
        single_result([(1, 1, 20, 20)], [0.9], [0], names={0: "person"}),
        single_result([], [], [], names={0: "person"}),
    ]

    class SequenceModel:
        def __init__(self, sequence: list[Any]) -> None:
            self._sequence = list(sequence)

        def predict(self, **kwargs: Any) -> Any:
            return [self._sequence.pop(0)]

    detector = Detector(settings, model_factory=FactorySpy(SequenceModel(detections)))
    output = tmp_path / "annotations.json"
    result = generate_annotations_from_video(
        video,
        settings,
        detector=detector,
        output_path=output,
        quality_control=True,
    )
    assert result.total_annotations == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["metadata"]["annotation_source"] == "ai_pseudo_label"
    assert payload["frames"][0]["annotations"][0]["annotation_source"] == "ai_pseudo_label"
    assert "quality_control" in payload
    assert payload["quality_control"]["total_annotations"] == 1


def test_build_crossing_timeline_empty_and_populated() -> None:
    from dashboard.visualizations import build_crossing_timeline

    assert build_crossing_timeline([]) is None
    chart = build_crossing_timeline(
        [
            {
                "source_frame": 10,
                "timestamp_seconds": 0.5,
                "direction": "in",
                "label": "car",
                "track_id": 3,
            }
        ]
    )
    assert chart is not None


def test_summarize_video_result_and_events_csv() -> None:
    import app

    class FakeResult:
        video_path = Path("data/samples/v.mp4")
        frames_processed = 10
        total_frames = 100
        total_detections = 25
        average_inference_ms = 400.0
        processing_seconds = 3.0
        processing_fps = 3.33
        unique_tracks = 4
        total_crossings = 1
        in_count = 1
        out_count = 0
        directional_counts = {"car": {"in": 1, "out": 0, "total": 1}}
        crossing_events = [
            {
                "event_id": 1,
                "video": "v.mp4",
                "source_frame": 9,
                "timestamp_seconds": 0.3,
                "track_id": 2,
                "label": "car",
                "direction": "in",
                "confidence": 0.8,
                "from": [10.0, 20.0],
                "to": [10.0, 30.0],
                "line": {"start": [0.0, 24.0], "end": [64.0, 24.0]},
            }
        ]
        max_active_tracks = 2
        average_active_tracks = 1.5
        interrupted = False

        def __getattr__(self, name: str) -> Any:
            raise AttributeError(name)

    result = FakeResult()
    summary = app.summarize_video_result(result)
    assert summary["frames_processed"] == 10
    assert summary["in_count"] == 1
    assert len(summary["crossing_events"]) == 1
    csv_text = app.crossing_events_csv(summary["crossing_events"])
    header = csv_text.splitlines()[0]
    assert "timestamp_seconds" in header
    assert "line_x1" in header
    assert "v.mp4" in csv_text
