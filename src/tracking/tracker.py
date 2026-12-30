"""ByteTrack-style multi-object tracking for VisionTrack AI.

The tracker uses the standalone implementation in ``src.tracking.bytetrack``.
It does not import Ultralytics or any AGPL-licensed tracker code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config.settings import Settings, load_settings
from src.detection.detector import Detection
from src.detection.preprocessing import validate_frame
from src.exceptions import ConfigurationError, ProcessingError, ValidationError
from src.logging_utils import get_logger
from src.tracking.bytetrack import ByteTrackDetection, ByteTrackTracker

logger = get_logger("tracking.tracker")


@dataclass
class Track:
    """One tracked object and its history across frames."""

    track_id: int
    label: str
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    confidence: float = 0.0

    def last_box(self) -> tuple[float, float, float, float] | None:
        """Return the most recent bounding box, or None when empty."""
        return self.boxes[-1] if self.boxes else None


class Tracker:
    """Standalone ByteTrack wrapper with persistent IDs and CPU-friendly operation.

    ``frame_rate`` sets the frame rate used to scale the lost-track buffer
    (``track_buffer`` is defined in frames at 30 FPS). When it is ``None``,
    ``settings.tracking.frame_rate`` is used. Pass the video frame rate when
    it is known so the lost buffer keeps the same time length.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        byte_tracker: Any | None = None,
        frame_rate: int | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.settings.validate()
        if frame_rate is not None:
            if isinstance(frame_rate, bool) or int(frame_rate) < 1:
                raise ConfigurationError(f"frame_rate must be at least 1, got {frame_rate!r}")
            frame_rate = int(frame_rate)
        self._frame_rate = frame_rate
        self._byte_tracker = byte_tracker or self._create_byte_tracker()
        self._tracks: dict[int, Track] = {}
        self._frame_id = 0
        self._closed = False

    @property
    def is_closed(self) -> bool:
        """Return True after ``close`` has been called."""
        return self._closed

    @property
    def tracks(self) -> list[Track]:
        """Return all tracks known to this tracker."""
        return list(self._tracks.values())

    def diagnostics(self) -> dict[str, Any]:
        """Return tracker counters and the distribution of track lifetimes.

        New tracks are tentative until the next matched frame, except on the
        global first frame where new tracks activate immediately. All tracks in
        ``tracks`` therefore have at least 1 hit.
        """
        stats: dict[str, Any] = {}
        getter = getattr(self._byte_tracker, "diagnostics", None)
        if callable(getter):
            stats.update(getter())
        hits = [int(track.hits) for track in self._tracks.values()]
        stats.update(
            {
                "tracks_confirmed": len(hits),
                "tracks_hits_2_4": sum(1 for value in hits if 2 <= value <= 4),
                "tracks_hits_5_29": sum(1 for value in hits if 5 <= value <= 29),
                "tracks_hits_30_plus": sum(1 for value in hits if value >= 30),
                "max_track_hits": max(hits, default=0),
                "mean_track_hits": round(sum(hits) / len(hits), 2) if hits else 0.0,
            }
        )
        return stats

    def _create_byte_tracker(self) -> ByteTrackTracker:
        tracking = self.settings.tracking
        try:
            return ByteTrackTracker(
                track_high_thresh=tracking.track_high_thresh,
                track_low_thresh=tracking.track_low_thresh,
                new_track_thresh=tracking.new_track_thresh,
                track_buffer=tracking.track_buffer,
                match_thresh=tracking.match_thresh,
                frame_rate=(tracking.frame_rate if self._frame_rate is None else self._frame_rate),
            )
        except Exception as exc:
            raise ProcessingError(f"Cannot initialize ByteTrack: {exc}") from exc

    def reset(self) -> None:
        """Clear all tracks and restart ByteTrack IDs."""
        self._tracks.clear()
        self._frame_id = 0
        self._byte_tracker = self._create_byte_tracker()

    def close(self) -> None:
        """Release tracker state."""
        self.reset()
        self._closed = True

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def update(self, detections: list[Detection] | tuple[Detection, ...]) -> list[Track]:
        """Update tracks with detections from one frame and return active tracks."""
        if self._closed:
            raise ProcessingError("Tracker has been closed")
        if not isinstance(detections, (list, tuple)):
            raise ValidationError("detections must be a list or tuple")

        detection_list = list(detections)
        tracker_detections = [
            ByteTrackDetection(
                x1=float(detection.x1),
                y1=float(detection.y1),
                x2=float(detection.x2),
                y2=float(detection.y2),
                confidence=float(detection.confidence),
                class_id=int(detection.class_id),
                label=str(detection.label),
            )
            for detection in detection_list
        ]

        self._frame_id += 1
        try:
            outputs = self._byte_tracker.update(tracker_detections)
        except Exception as exc:
            raise ProcessingError(f"Tracking update failed: {exc}") from exc

        active_tracks: list[Track] = []
        for output in outputs:
            track_id = int(output.track_id)
            track = self._tracks.get(track_id)
            if track is None:
                track = Track(track_id=track_id, label=str(output.label))
                self._tracks[track_id] = track
            track.label = str(output.label)
            track.boxes.append(
                (float(output.x1), float(output.y1), float(output.x2), float(output.y2))
            )
            track.age = self._frame_id
            track.hits += 1
            track.confidence = float(output.confidence)
            active_tracks.append(track)

        logger.debug("Tracked %d object(s) in frame %d", len(active_tracks), self._frame_id)
        return active_tracks


def annotate_tracked_frame(
    image: np.ndarray,
    tracks: list[Track] | tuple[Track, ...],
) -> np.ndarray:
    """Draw tracked boxes, labels and persistent IDs on a frame."""
    frame = validate_frame(image).copy()
    if not tracks:
        return frame

    height, width = frame.shape[:2]
    thickness = max(1, round(min(height, width) / 300))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(height, width) / 1200.0)
    text_thickness = max(1, thickness - 1)
    line_type = cv2.LINE_AA

    for track in tracks:
        box = track.last_box()
        if box is None:
            continue
        x1 = int(round(min(box[0], box[2])))
        y1 = int(round(min(box[1], box[3])))
        x2 = int(round(max(box[0], box[2])))
        y2 = int(round(max(box[1], box[3])))
        color = (56, 56, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, line_type)

        text = f"{track.label} ID {track.track_id} {track.confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, text_thickness
        )
        text_y = y1 - 4
        if text_y - text_height - baseline < 0:
            text_y = min(y2 + text_height + baseline + 4, height - 1)
        text_x = max(0, min(x1, width - text_width - 1))
        box_top = max(0, text_y - text_height - baseline)
        cv2.rectangle(
            frame,
            (text_x, box_top),
            (min(width - 1, text_x + text_width + 2), min(height - 1, text_y + baseline)),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            text,
            (text_x + 1, text_y),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            line_type,
        )
    return frame
