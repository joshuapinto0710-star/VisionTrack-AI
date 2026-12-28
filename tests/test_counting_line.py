"""Tests for dashboard counting-line configuration."""

from __future__ import annotations

import pytest

import app
from src.exceptions import ValidationError


def test_default_counting_line_spans_full_width_at_middle() -> None:
    assert app.default_counting_line(1920, 1080) == (0, 540, 1920, 540)
    assert app.default_counting_line(640, 480) == (0, 240, 640, 240)
    assert app.default_counting_line(320, 240) == (0, 120, 320, 120)


def test_default_counting_line_handles_portrait_video() -> None:
    assert app.default_counting_line(1080, 1920) == (0, 960, 1080, 960)


def test_default_counting_line_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValidationError):
        app.default_counting_line(0, 1080)
    with pytest.raises(ValidationError):
        app.default_counting_line(1920, 0)


def test_validate_counting_line_accepts_custom_line() -> None:
    assert app.validate_counting_line((10, 20, 1910, 20), 1920, 1080) == (10, 20, 1910, 20)


def test_validate_counting_line_rejects_out_of_bounds_and_degenerate() -> None:
    with pytest.raises(ValidationError):
        app.validate_counting_line((0, 10, 1921, 10), 1920, 1080)
    with pytest.raises(ValidationError):
        app.validate_counting_line((0, 1081, 1920, 1081), 1920, 1080)
    with pytest.raises(ValidationError):
        app.validate_counting_line((5, 5, 5, 5), 1920, 1080)


def test_resolve_counting_line_disabled_returns_none() -> None:
    assert app.resolve_counting_line((0, 10, 10, 10), 1920, 1080, enabled=False) is None


def test_resolve_counting_line_uses_default_when_none() -> None:
    assert app.resolve_counting_line(None, 320, 240) == (0, 120, 320, 120)


def test_uploaded_video_dimensions_returns_none_for_invalid_upload() -> None:
    class UploadedFile:
        def __init__(self, name: str, data: bytes) -> None:
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    uploaded = UploadedFile("bad.mp4", b"not-a-video")
    assert app._uploaded_video_dimensions(uploaded) is None
