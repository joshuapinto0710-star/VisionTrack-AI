"""Tests for video metadata extraction and frame-by-frame processing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from config.settings import Settings
from src.detection.detector import Detector
from src.exceptions import ConfigurationError, ProcessingError, ValidationError
from src.processing import video_processor as video_processor_module
from src.processing.video_processor import (
    VideoMetadata,
    VideoProcessingResult,
    get_video_metadata,
    process_video,
    validate_video_file,
)
from tests.test_detector import FactorySpy, FakeModel, single_result


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    return Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


@pytest.fixture
def video_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"not-a-real-video")
    return path


def make_detector(settings: Settings, results: list | None = None) -> Detector:
    model = FakeModel([] if results is None else results)
    return Detector(settings, model_factory=FactorySpy(model))


def make_frame(width: int = 64, height: int = 48) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def make_capture(
    monkeypatch: pytest.MonkeyPatch, frames: list[tuple[bool, object]], metadata: dict | None = None
) -> MagicMock:
    metadata = metadata or {
        cv2.CAP_PROP_FRAME_WIDTH: 64,
        cv2.CAP_PROP_FRAME_HEIGHT: 48,
        cv2.CAP_PROP_FPS: 25.0,
        cv2.CAP_PROP_FRAME_COUNT: 10,
    }
    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.get.side_effect = lambda prop: metadata.get(prop, 0)
    capture.read.side_effect = frames
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    return capture


def make_writer(monkeypatch: pytest.MonkeyPatch, is_open: bool = True) -> MagicMock:
    writer = MagicMock()
    writer.isOpened.return_value = is_open
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args, **kwargs: writer)
    monkeypatch.setattr(cv2, "VideoWriter_fourcc", lambda *args: 0)
    return writer


def test_validate_video_file_rejects_missing_and_unsupported(
    tmp_path: Path, settings: Settings
) -> None:
    with pytest.raises(ValidationError):
        validate_video_file(tmp_path / "missing.mp4", settings)

    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_video_file(text, settings)


def test_get_video_metadata_returns_metadata(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    capture = make_capture(monkeypatch, [])
    metadata = get_video_metadata(video_file, settings)

    assert isinstance(metadata, VideoMetadata)
    assert metadata.width == 64
    assert metadata.height == 48
    assert metadata.fps == 25.0
    assert metadata.frame_count == 10
    assert metadata.duration_seconds == pytest.approx(0.4)
    assert capture.release.called


def test_get_video_metadata_rejects_corrupt_video(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    capture = MagicMock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)

    with pytest.raises(ProcessingError):
        get_video_metadata(video_file, settings)
    assert capture.release.called


def test_process_video_processes_frames_and_saves_output(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    frames = [make_frame() for _ in range(2)]
    make_capture(monkeypatch, [(True, frame) for frame in frames] + [(False, None)])
    writer = make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([(1.0, 2.0, 10.0, 20.0)], [0.9], [0])])

    result = process_video(video_file, settings, detector=detector)

    assert isinstance(result, VideoProcessingResult)
    assert result.frames_processed == 2
    assert result.total_detections == 2
    assert result.width == 64
    assert result.height == 48
    assert result.fps == 25.0
    assert result.total_frames == 10
    assert result.output_path is not None
    assert result.output_path.name == "sample_annotated.mp4"
    assert result.annotated_video_path == result.output_path
    assert writer.write.call_count == 2
    assert writer.release.called


def test_process_video_reuses_detector_settings(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([], [], [])])

    result = process_video(video_file, detector=detector)

    assert result.frames_processed == 1
    assert result.video_path == video_file.resolve()


def test_process_video_rejects_mismatched_settings(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    other_settings = Settings(
        project_root=settings.project_root,
        models_dir=settings.models_dir,
        outputs_dir=settings.outputs_dir / "other",
        data_dir=settings.data_dir,
    )
    detector = make_detector(other_settings, [single_result([], [], [])])

    with pytest.raises(ConfigurationError):
        process_video(video_file, settings, detector=detector)


def test_process_video_writer_initialization_failure_cleans_up(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    writer = make_writer(monkeypatch, False)
    detector = make_detector(settings, [single_result([], [], [])])

    with pytest.raises(ProcessingError):
        process_video(video_file, settings, detector=detector)

    assert writer.release.called


def test_process_video_empty_video_raises(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(False, None)])
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([], [], [])])

    with pytest.raises(ProcessingError):
        process_video(video_file, settings, detector=detector)


def test_process_video_failed_frame_read_after_start_raises(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(True, make_frame()), (True, None)])
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([], [], [])])

    with pytest.raises(ProcessingError):
        process_video(video_file, settings, detector=detector)


def test_process_video_statistics_are_populated(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(True, make_frame()), (True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([(0.0, 0.0, 1.0, 1.0)], [0.8], [0])])

    result = process_video(video_file, settings, detector=detector)

    assert result.frames_processed == 2
    assert result.total_detections == 2
    assert result.average_inference_ms >= 0.0
    assert result.processing_seconds >= 0.0
    assert result.processing_fps >= 0.0
    assert result.effective_processing_fps == result.processing_fps
    assert result.processing_duration == result.processing_seconds


def test_process_video_custom_output_filename(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([], [], [])])

    result = process_video(video_file, settings, detector=detector, output_filename="custom.mp4")

    assert result.output_path is not None
    assert result.output_path.name == "custom.mp4"


def test_process_video_cleans_capture_on_writer_failure(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    capture = make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    make_writer(monkeypatch, False)
    detector = make_detector(settings, [single_result([], [], [])])

    with pytest.raises(ProcessingError):
        process_video(video_file, settings, detector=detector)

    assert capture.release.called


def test_video_processing_result_aliases() -> None:
    result = VideoProcessingResult(output_path=Path("out.mp4"))
    assert result.annotated_video_path == Path("out.mp4")
    assert result.output_video_path == Path("out.mp4")


def test_process_video_module_exports_aliases() -> None:
    assert video_processor_module.process_video_file is process_video
    assert video_processor_module.run_video_processing is process_video
    assert video_processor_module.extract_video_metadata is get_video_metadata


def test_convert_video_to_h264_returns_false_without_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from src.processing import video_processor as vp

    monkeypatch.setattr(shutil, "which", lambda name: None)
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"not-a-real-video")
    assert vp._convert_video_to_h264(path) is False
    assert path.exists()


def test_convert_video_to_h264_preserves_original_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import subprocess

    from src.processing import video_processor as vp

    monkeypatch.setattr(shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    path = tmp_path / "sample.mp4"
    original = b"original-bytes"
    path.write_bytes(original)
    assert vp._convert_video_to_h264(path) is False
    assert path.read_bytes() == original


def test_process_video_uses_first_frame_dimensions_for_writer(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    # Metadata says 64x48 but the decoder returns 80x60 frames (for example after rotation).
    make_capture(monkeypatch, [(True, make_frame(width=80, height=60)), (False, None)])
    created: dict[str, object] = {}
    writer = MagicMock()
    writer.isOpened.return_value = True

    def fake_writer(*args: object, **kwargs: object) -> MagicMock:
        created["size"] = args[3]
        return writer

    monkeypatch.setattr(cv2, "VideoWriter", fake_writer)
    monkeypatch.setattr(cv2, "VideoWriter_fourcc", lambda *args: 0)
    detector = make_detector(settings, [single_result([], [], [])])

    result = process_video(video_file, settings, detector=detector)

    assert created["size"] == (80, 60)
    assert result.width == 80
    assert result.height == 60
    assert writer.write.call_count == 1


def test_process_video_uses_video_frame_rate_for_tracker(
    monkeypatch: pytest.MonkeyPatch, video_file: Path, settings: Settings
) -> None:
    from src.processing import video_processor as vp

    make_capture(
        monkeypatch,
        [(True, make_frame()), (False, None)],
        metadata={
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FPS: 15.0,
            cv2.CAP_PROP_FRAME_COUNT: 1,
        },
    )
    make_writer(monkeypatch, True)
    detector = make_detector(settings, [single_result([(1.0, 2.0, 10.0, 20.0)], [0.9], [0])])
    seen: dict[str, object] = {}
    original_tracker = vp.Tracker

    def tracker_spy(active: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return original_tracker(active, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(vp, "Tracker", tracker_spy)
    process_video(video_file, settings, detector=detector, tracking=True)
    assert seen.get("frame_rate") == 15
