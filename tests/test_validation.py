"""Tests for image and video input validation and planned processing stubs."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings
from src.exceptions import ProcessingError, ValidationError
from src.processing.image_processor import process_image, validate_image_file
from src.processing.video_processor import process_video, validate_video_file


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


def test_validate_image_file_accepts_supported(tmp_path: Path, settings: Settings) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"image-bytes")
    assert validate_image_file(image, settings) == image.resolve()


def test_validate_image_file_rejects_video(tmp_path: Path, settings: Settings) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")
    with pytest.raises(ValidationError):
        validate_image_file(video, settings)


def test_validate_video_file_accepts_supported(tmp_path: Path, settings: Settings) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video-bytes")
    assert validate_video_file(video, settings) == video.resolve()


def test_validate_video_file_rejects_image(tmp_path: Path, settings: Settings) -> None:
    image = tmp_path / "photo.png"
    image.write_bytes(b"image-bytes")
    with pytest.raises(ValidationError):
        validate_video_file(image, settings)


def test_process_video_rejects_invalid_video(tmp_path: Path, settings: Settings) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not-a-real-video")
    with pytest.raises((ValidationError, ProcessingError)):
        process_video(video, settings)


def test_process_image_validates_before_processing(tmp_path: Path, settings: Settings) -> None:
    with pytest.raises(ValidationError):
        process_image(tmp_path / "missing.png", settings)
