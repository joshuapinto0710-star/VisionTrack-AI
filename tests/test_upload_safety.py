"""Regression tests for upload validation, temp cleanup and clean export names."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config.settings import Settings
from src.detection.detector import Detector
from src.exceptions import ProcessingError, ValidationError
from tests.test_detector import FactorySpy, FakeModel, single_result


class Uploaded:
    def __init__(self, name: str, data: bytes, *, size: int | None = None) -> None:
        self.name = name
        self._data = data
        self.size = len(data) if size is None else size

    def getvalue(self) -> bytes:
        return self._data


def _settings(tmp_path: Path) -> Settings:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    return Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


def _png_bytes() -> bytes:
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", frame)
    assert success
    return encoded.tobytes()


def _tiny_clip(path: Path, frames: int = 4) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(frames):
        writer.write(np.full((48, 64, 3), 120, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def _local_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send app temp uploads to a test folder and return that folder."""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    real_mkdtemp = tempfile.mkdtemp

    def local_mkdtemp(prefix: str | None = None, dir: str | None = None) -> str:
        return real_mkdtemp(prefix=prefix, dir=str(uploads))

    monkeypatch.setattr("app.tempfile.mkdtemp", local_mkdtemp)
    return uploads


def test_validate_uploaded_file_rejects_bad_extension_empty_and_large() -> None:
    import app

    formats = (".png", ".mp4")
    with pytest.raises(ValidationError, match="Unsupported image format"):
        app.validate_uploaded_file(Uploaded("notes.txt", b"hello"), formats, "image")
    with pytest.raises(ValidationError, match="empty"):
        app.validate_uploaded_file(Uploaded("empty.png", b""), formats, "image")
    with pytest.raises(ValidationError, match="too large"):
        app.validate_uploaded_file(
            Uploaded("big.png", b"x", size=app.MAX_UPLOAD_BYTES + 1), formats, "image"
        )
    assert app.validate_uploaded_file(Uploaded("ok.png", b"x", size=1), formats, "image") == ".png"


def test_dashboard_image_upload_rejected_before_temp_or_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    called = {"factory": 0}

    def fail_factory(_path: Path) -> Any:
        called["factory"] += 1
        raise AssertionError("detector must not load for an invalid upload")

    monkeypatch.setattr("src.processing.image_processor.get_detector", fail_factory)
    for upload in (
        Uploaded("notes.txt", b"hello"),
        Uploaded("empty.png", b""),
        Uploaded("huge.png", b"x", size=app.MAX_UPLOAD_BYTES + 1),
    ):
        with pytest.raises(ValidationError):
            app.run_image_detection(upload, settings)
    assert called["factory"] == 0
    assert list(uploads.iterdir()) == []


def test_dashboard_image_output_uses_clean_name_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    detector = Detector(
        settings,
        model_factory=FactorySpy(
            FakeModel([single_result([(1, 1, 10, 10)], [0.9], [0], names={0: "person"})])
        ),
    )
    monkeypatch.setattr("src.processing.image_processor.get_detector", lambda active=None: detector)

    output = app.run_image_detection(Uploaded("my photo (1).png", _png_bytes()), settings)
    annotated_path = Path(output["annotated_path"])
    assert annotated_path.name == "my_photo__1_annotated.jpg"
    assert annotated_path.parent == settings.image_output_dir.resolve()
    assert output["result"].total_detections == 1
    assert list(uploads.iterdir()) == []


def test_video_job_clean_names_temp_cleanup_and_traversal_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    clip = _tiny_clip(tmp_path / "source.mp4")
    detector = Detector(
        settings,
        model_factory=FactorySpy(
            FakeModel([single_result([(10, 10, 50, 40)], [0.9], [0], names={0: "person"})] * 4)
        ),
    )
    monkeypatch.setattr("src.processing.video_processor.get_detector", lambda _settings: detector)

    job = app.create_video_job(
        Uploaded("../../My Clip (1).mp4", clip),
        settings,
        mode="Tracking + analytics",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
        max_frames=3,
    )
    temp_path = Path(job["temp_path"])
    assert temp_path.name == "My_Clip__1.mp4"
    assert temp_path.parent.parent == uploads
    assert job["owned_temp"] is True
    while job["session"].step(max_frames=1):
        pass
    output = app.finish_video_job(job, "state-clean")
    result = output["result"]
    assert result.frames_processed == 3
    assert result.output_path is not None
    assert result.output_path.name == "My_Clip__1_annotated.mp4"
    assert result.output_path.parent == settings.video_output_dir.resolve()
    summary = app.summarize_video_result(result)
    assert summary["video"] == "My_Clip__1.mp4"
    assert not temp_path.exists()
    assert list(uploads.iterdir()) == []


def test_discard_video_job_removes_temp_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    clip = _tiny_clip(tmp_path / "source.mp4")
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([single_result([], [], [])])),
    )
    monkeypatch.setattr("src.processing.video_processor.get_detector", lambda _settings: detector)
    job = app.create_video_job(
        Uploaded("clip.mp4", clip),
        settings,
        mode="Detection only",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
    )
    assert list(uploads.iterdir()) != []
    app.discard_video_job(job)
    assert list(uploads.iterdir()) == []


def test_malformed_video_upload_raises_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    with pytest.raises(ProcessingError):
        app.create_video_job(
            Uploaded("broken.mp4", b"this is not a video"),
            settings,
            mode="Tracking",
            counting_line_enabled=False,
            line_coordinates=(0, 0, 0, 0),
        )
    assert list(uploads.iterdir()) == []


def test_sample_recording_is_used_in_place_not_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app

    settings = _settings(tmp_path)
    uploads = _local_temp(tmp_path, monkeypatch)
    sample = tmp_path / "data" / "samples" / "2024-04-23 10-31-54.mp4"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(_tiny_clip(tmp_path / "clip.mp4"))
    detector = Detector(
        settings,
        model_factory=FactorySpy(FakeModel([single_result([], [], [])] * 4)),
    )
    monkeypatch.setattr("src.processing.video_processor.get_detector", lambda _settings: detector)
    job = app.create_video_job(
        app.LocalVideoFile(sample),
        settings,
        mode="Tracking",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
        max_frames=2,
    )
    assert Path(job["temp_path"]) == sample
    assert job["owned_temp"] is False
    assert list(uploads.iterdir()) == []
    while job["session"].step(max_frames=1):
        pass
    output = app.finish_video_job(job, "state-sample")
    assert sample.exists()
    assert output["result"].frames_processed == 2
    assert output["result"].output_path.name == "2024-04-23_10-31-54_annotated.mp4"
    assert list(uploads.iterdir()) == []


def test_safe_stem_strips_paths_and_unsafe_characters() -> None:
    import app

    assert app._safe_stem("../../evil.mp4") == "evil"
    assert app._safe_stem("..\\..\\evil name.mp4") == "evil_name"
    assert app._safe_stem("") == "upload"
    assert app._upload_name(Uploaded("C:\\temp\\clip.mp4", b"")) == "clip.mp4"


def test_video_summary_markdown_contains_counts_events_and_flags() -> None:
    import app

    summary = {
        "video": "v.mp4",
        "frames_processed": 10,
        "total_frames": 100,
        "started_from_frame": 5,
        "total_detections": 25,
        "empty_detection_frames": 2,
        "unique_tracks": 4,
        "max_active_tracks": 2,
        "processing_seconds": 3.0,
        "processing_fps": 3.33,
        "interrupted": True,
        "total_crossings": 1,
        "in_count": 1,
        "out_count": 0,
        "unique_counts": {"car": 3, "person": 1},
        "directional_counts": {"car": {"in": 1, "out": 0, "total": 1}},
        "crossing_events": [
            {
                "event_id": 1,
                "source_frame": 9,
                "timestamp_seconds": 0.3,
                "track_id": 2,
                "label": "car",
                "direction": "in",
            }
        ],
    }
    text = app.video_summary_markdown(summary)
    assert text.startswith("# VisionTrack AI video summary")
    assert "- Video: v.mp4" in text
    assert "| car | 3 |" in text
    assert "| car | 1 | 0 | 1 |" in text
    assert "| 1 | 9 | 0.3 | 2 | car | in |" in text
    assert "- Interrupted (partial): yes" in text
