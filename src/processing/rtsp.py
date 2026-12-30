"""RTSP live-stream input support for VisionTrack AI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class RTSPConnection:
    url: str
    capture: Any = None
    connected: bool = False
    last_error: str | None = None
    frames_received: int = 0

    def connect(self, timeout_seconds: float = 5.0) -> bool:
        self.disconnect()
        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            # Try to read one frame to confirm.
            deadline = time.time() + timeout_seconds
            ok = False
            frame = None
            while time.time() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
                time.sleep(0.2)
            if ok and frame is not None:
                self.capture = cap
                self.connected = True
                self.last_error = None
                self.frames_received += 1
                # store last frame? no
                self._last_frame = frame
                return True
            cap.release()
            self.last_error = "Could not read a frame from the stream."
            self.connected = False
            return False
        except Exception as exc:  # pragma: no cover
            self.last_error = str(exc)
            self.connected = False
            return False

    def read_frame(self) -> np.ndarray | None:
        if self.capture is None:
            return None
        ok, frame = self.capture.read()
        if ok and frame is not None:
            self.frames_received += 1
            return frame
        # Try reconnect.
        self.connected = False
        self.last_error = "Frame read failed; stream may have ended."
        return None

    def disconnect(self) -> None:
        if self.capture is not None:
            import contextlib

            with contextlib.suppress(Exception):
                self.capture.release()
        self.capture = None
        self.connected = False

    @property
    def is_connected(self) -> bool:
        return self.connected and self.capture is not None


def validate_rtsp_url(url: str) -> bool:
    return isinstance(url, str) and url.lower().startswith("rtsp://") and len(url) > len("rtsp://")
