"""Tests for webcam capture helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.exceptions import ProcessingError, ValidationError
from src.processing.webcam import capture_webcam_frame, open_video_source, read_frame


def test_capture_webcam_frame_invalid_index():
    with pytest.raises(ValidationError):
        capture_webcam_frame("abc")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        capture_webcam_frame(-1)


def test_capture_webcam_frame_success():
    fake_frame = np.zeros((24, 32, 3), dtype=np.uint8)
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = True
    mock_capture.read.return_value = (True, fake_frame)
    with patch("src.processing.webcam.cv2.VideoCapture", return_value=mock_capture):
        result = capture_webcam_frame(0)
    assert result.shape == (24, 32, 3)
    mock_capture.release.assert_called()


def test_capture_webcam_frame_failure():
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = False
    patcher = patch("src.processing.webcam.cv2.VideoCapture", return_value=mock_capture)
    with patcher, pytest.raises(ProcessingError):
        capture_webcam_frame(0)


def test_open_video_source_failure():
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = False
    patcher = patch("src.processing.webcam.cv2.VideoCapture", return_value=mock_capture)
    with patcher, pytest.raises(ProcessingError):
        open_video_source("rtsp://example.com/stream")


def test_read_frame_success():
    fake_frame = np.zeros((24, 32, 3), dtype=np.uint8)
    mock_capture = MagicMock()
    mock_capture.read.return_value = (True, fake_frame)
    result = read_frame(mock_capture)
    assert result.shape == (24, 32, 3)
