"""Tests for image loading and frame validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import Settings
from src.detection.preprocessing import load_image, preprocess_frame, validate_frame
from src.exceptions import ValidationError


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


def write_image(path: Path, image: np.ndarray, extension: str | None = None) -> Path:
    ok, encoded = cv2.imencode(extension or path.suffix, image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def test_load_image_png_keeps_bgr_pixels(tmp_path: Path, settings: Settings) -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 30)  # BGR order as written by OpenCV
    path = write_image(tmp_path / "sample.png", image)

    loaded = load_image(path, settings)

    assert loaded.shape == (40, 60, 3)
    assert loaded.dtype == np.uint8
    assert tuple(int(v) for v in loaded[0, 0]) == (10, 20, 30)


def test_load_image_jpeg_and_uppercase_extension(tmp_path: Path, settings: Settings) -> None:
    image = np.full((30, 50, 3), 128, dtype=np.uint8)
    jpg = write_image(tmp_path / "photo.JPG", image)
    png = write_image(tmp_path / "photo2.PNG", image)

    assert load_image(jpg, settings).shape == (30, 50, 3)
    assert load_image(png, settings).shape == (30, 50, 3)


def test_load_image_grayscale_is_expanded_to_bgr(tmp_path: Path, settings: Settings) -> None:
    gray = np.full((20, 25), 200, dtype=np.uint8)
    path = write_image(tmp_path / "gray.png", gray)

    loaded = load_image(path, settings)

    assert loaded.shape == (20, 25, 3)
    assert np.all(loaded == 200)


def test_load_image_supports_non_ascii_path(tmp_path: Path, settings: Settings) -> None:
    folder = tmp_path / "imágenes"
    folder.mkdir()
    path = write_image(folder / "foto_ñ.png", np.full((10, 12, 3), 5, dtype=np.uint8))

    loaded = load_image(path, settings)

    assert loaded.shape == (10, 12, 3)


def test_corrupted_image_raises_validation_error(tmp_path: Path, settings: Settings) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"this is not a real image")

    with pytest.raises(ValidationError, match="corrupted"):
        load_image(path, settings)


def test_truncated_image_raises_validation_error(tmp_path: Path, settings: Settings) -> None:
    image = np.random.default_rng(0).integers(0, 255, (60, 60, 3), dtype=np.uint8)
    path = write_image(tmp_path / "truncated.png", image)
    path.write_bytes(path.read_bytes()[:120])

    with pytest.raises(ValidationError):
        load_image(path, settings)


def test_load_image_rejects_unsupported_missing_and_empty(
    tmp_path: Path, settings: Settings
) -> None:
    text = tmp_path / "notes.txt"
    text.write_text("not an image", encoding="utf-8")
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")

    with pytest.raises(ValidationError):
        load_image(text, settings)
    with pytest.raises(ValidationError):
        load_image(tmp_path / "missing.png", settings)
    with pytest.raises(ValidationError):
        load_image(empty, settings)
    with pytest.raises(ValidationError):
        load_image("", settings)


def test_validate_frame_accepts_bgr() -> None:
    frame = np.zeros((10, 20, 3), dtype=np.uint8)
    result = validate_frame(frame)
    assert result.shape == (10, 20, 3)
    assert result.dtype == np.uint8


def test_validate_frame_converts_grayscale_and_bgra() -> None:
    gray2d = np.full((8, 9), 77, dtype=np.uint8)
    assert validate_frame(gray2d).shape == (8, 9, 3)

    gray3d = np.full((8, 9, 1), 77, dtype=np.uint8)
    assert validate_frame(gray3d).shape == (8, 9, 3)

    bgra = np.zeros((8, 9, 4), dtype=np.uint8)
    bgra[:, :] = (1, 2, 3, 255)
    converted = validate_frame(bgra)
    assert converted.shape == (8, 9, 3)
    assert tuple(int(v) for v in converted[0, 0]) == (1, 2, 3)


@pytest.mark.parametrize(
    "bad_frame",
    [
        None,
        "image",
        [[1, 2], [3, 4]],
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10, 3), dtype=np.int16),
        np.zeros((1, 10, 10, 3), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((10, 10, 5), dtype=np.uint8),
        np.zeros((0, 10, 3), dtype=np.uint8),
    ],
)
def test_validate_frame_rejects_invalid_input(bad_frame: object) -> None:
    with pytest.raises(ValidationError):
        validate_frame(bad_frame)


def test_preprocess_frame_does_not_resize_or_change_pixels() -> None:
    frame = np.full((32, 48, 3), 42, dtype=np.uint8)
    processed = preprocess_frame(frame, image_size=640)
    assert processed.shape == (32, 48, 3)
    assert np.array_equal(processed, frame)


def test_preprocess_frame_validates_image_size() -> None:
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValidationError):
        preprocess_frame(frame, image_size=0)
    with pytest.raises(ValidationError):
        preprocess_frame(frame, image_size=-640)
    with pytest.raises(ValidationError):
        preprocess_frame(frame, image_size=12.5)  # type: ignore[arg-type]


def test_preprocess_frame_rejects_invalid_frame() -> None:
    with pytest.raises(ValidationError):
        preprocess_frame(np.zeros((10, 10, 3), dtype=np.float32))
