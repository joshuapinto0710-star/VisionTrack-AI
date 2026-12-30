"""Standalone ByteTrack-style multi-object tracker.

This module is a clean-room implementation of the two-stage association
algorithm described in Zhang et al., "ByteTrack: Multi-Object Tracking by
Associating Every Detection Box" (ECCV 2022). It does not copy source code from
FoundationVision/ByteTrack, DeepSORT, or Ultralytics. The Kalman filter below is
implemented from standard linear Kalman filter equations with NumPy.

Algorithm attribution:
    Yifu Zhang et al. ByteTrack: Multi-Object Tracking by Associating Every
    Detection Box. ECCV 2022. https://arxiv.org/abs/2110.06864
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class TrackState(IntEnum):
    """Lifecycle state of one tracked object."""

    TENTATIVE = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass(frozen=True)
class ByteTrackDetection:
    """Detection passed to the standalone tracker."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str


@dataclass(frozen=True)
class ByteTrackOutput:
    """Active tracked object returned by the standalone tracker."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str


class _KalmanFilter:
    """Constant-velocity Kalman filter for image-space bounding boxes.

    The state is ``[cx, cy, width, height, vx, vy, vw, vh]``. The measurement
    is ``[cx, cy, width, height]``. The implementation uses standard linear
    Kalman equations and does not copy DeepSORT or ByteTrack source code.
    """

    def __init__(self) -> None:
        self._motion = np.eye(8, dtype=np.float64)
        self._motion[:4, 4:] = np.eye(4, dtype=np.float64)
        self._observation = np.zeros((4, 8), dtype=np.float64)
        self._observation[:4, :4] = np.eye(4, dtype=np.float64)
        self._identity = np.eye(8, dtype=np.float64)

    @staticmethod
    def _noise_scale(height: float) -> float:
        return max(float(height), 1.0)

    def _process_noise(self, mean: np.ndarray) -> np.ndarray:
        scale = self._noise_scale(float(mean[3]))
        std = np.array(
            [
                0.05 * scale,
                0.05 * scale,
                0.05 * scale,
                0.05 * scale,
                0.00625 * scale,
                0.00625 * scale,
                0.00625 * scale,
                0.00625 * scale,
            ],
            dtype=np.float64,
        )
        return np.diag(std * std)

    def _measurement_noise(self, mean: np.ndarray) -> np.ndarray:
        scale = self._noise_scale(float(mean[3]))
        std = np.array([0.05 * scale, 0.05 * scale, 0.05 * scale, 0.05 * scale])
        return np.diag(std * std)

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        measurement = np.asarray(measurement, dtype=np.float64).reshape(4)
        mean = np.concatenate([measurement, np.zeros(4, dtype=np.float64)])
        scale = self._noise_scale(float(measurement[3]))
        std = np.array(
            [
                0.1 * scale,
                0.1 * scale,
                0.1 * scale,
                0.1 * scale,
                0.01 * scale,
                0.01 * scale,
                0.01 * scale,
                0.01 * scale,
            ],
            dtype=np.float64,
        )
        return mean, np.diag(std * std)

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        predicted_mean = self._motion @ mean
        predicted_covariance = self._motion @ covariance @ self._motion.T + self._process_noise(
            mean
        )
        return predicted_mean, predicted_covariance

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        measurement = np.asarray(measurement, dtype=np.float64).reshape(4)
        projected_mean = self._observation @ mean
        projected_covariance = (
            self._observation @ covariance @ self._observation.T + self._measurement_noise(mean)
        )
        innovation = measurement - projected_mean
        gain = np.linalg.solve(
            projected_covariance,
            self._observation @ covariance,
        ).T
        new_mean = mean + gain @ innovation
        # Joseph form keeps the covariance symmetric and positive semidefinite.
        residual = self._identity - gain @ self._observation
        new_covariance = (
            residual @ covariance @ residual.T + gain @ (self._measurement_noise(mean)) @ gain.T
        )
        return new_mean, new_covariance


def _iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 1e-12)


def _iou_distance(
    tracks_a: list[_STrack],
    tracks_b: list[_STrack],
) -> np.ndarray:
    return 1.0 - _iou_matrix([track.tlbr for track in tracks_a], [track.tlbr for track in tracks_b])


def _fuse_score(cost: np.ndarray, detections: list[_STrack]) -> np.ndarray:
    if cost.size == 0:
        return cost
    scores = np.asarray([det.score for det in detections], dtype=np.float64)
    return 1.0 - (1.0 - cost) * scores[None, :]


def _greedy_assignment(
    cost: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cost.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost.shape[0]),
            np.arange(cost.shape[1]),
        )
    pairs = [
        (float(cost[row, col]), row, col)
        for row in range(cost.shape[0])
        for col in range(cost.shape[1])
        if cost[row, col] <= threshold
    ]
    pairs.sort()
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    matches: list[list[int]] = []
    for _value, row, col in pairs:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        matches.append([row, col])
    unmatched_rows = np.asarray(
        [row for row in range(cost.shape[0]) if row not in used_rows], dtype=int
    )
    unmatched_cols = np.asarray(
        [col for col in range(cost.shape[1]) if col not in used_cols], dtype=int
    )
    return (
        np.asarray(matches, dtype=int) if matches else np.empty((0, 2), dtype=int),
        unmatched_rows,
        unmatched_cols,
    )


def _linear_assignment(
    cost: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cost.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost.shape[0]),
            np.arange(cost.shape[1]),
        )
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return _greedy_assignment(cost, threshold)

    working = np.asarray(cost, dtype=np.float64).copy()
    working[working > threshold] = 1e6
    rows, cols = linear_sum_assignment(working)
    matches = [
        [int(row), int(col)]
        for row, col in zip(rows, cols, strict=True)
        if cost[row, col] <= threshold
    ]
    matched_rows = {row for row, _col in matches}
    matched_cols = {col for _row, col in matches}
    unmatched_rows = np.asarray(
        [row for row in range(cost.shape[0]) if row not in matched_rows], dtype=int
    )
    unmatched_cols = np.asarray(
        [col for col in range(cost.shape[1]) if col not in matched_cols], dtype=int
    )
    return (
        np.asarray(matches, dtype=int) if matches else np.empty((0, 2), dtype=int),
        unmatched_rows,
        unmatched_cols,
    )


class _STrack:
    """Internal single-object track."""

    _shared_kalman = _KalmanFilter()

    def __init__(self, detection: ByteTrackDetection) -> None:
        self._initial_tlwh = np.asarray(
            [
                detection.x1,
                detection.y1,
                max(detection.x2 - detection.x1, 1.0),
                max(detection.y2 - detection.y1, 1.0),
            ],
            dtype=np.float64,
        )
        self.score = float(detection.confidence)
        self.class_id = int(detection.class_id)
        self.label = str(detection.label)
        self._class_history: list[tuple[str, int, float]] = [
            (str(detection.label), int(detection.class_id), float(detection.confidence))
        ]
        self.track_id = 0
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None
        self.state = TrackState.TENTATIVE
        self.is_activated = False
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0

    @property
    def tlwh(self) -> np.ndarray:
        if self.mean is None:
            return self._initial_tlwh.copy()
        cx, cy, width, height = self.mean[:4]
        width = max(float(width), 1.0)
        height = max(float(height), 1.0)
        return np.asarray([cx - width / 2.0, cy - height / 2.0, width, height], dtype=np.float64)

    @property
    def tlbr(self) -> np.ndarray:
        tlwh = self.tlwh
        return np.asarray(
            [tlwh[0], tlwh[1], tlwh[0] + tlwh[2], tlwh[1] + tlwh[3]],
            dtype=np.float64,
        )

    @staticmethod
    def _xywh_to_measurement(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = (float(value) for value in box)
        return np.asarray(
            [
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
                max(x2 - x1, 1.0),
                max(y2 - y1, 1.0),
            ],
            dtype=np.float64,
        )

    def activate(self, frame_id: int, track_id: int) -> None:
        self.track_id = track_id
        measurement = self._xywh_to_measurement(
            np.asarray(
                [
                    self._initial_tlwh[0],
                    self._initial_tlwh[1],
                    self._initial_tlwh[0] + self._initial_tlwh[2],
                    self._initial_tlwh[1] + self._initial_tlwh[3],
                ],
                dtype=np.float64,
            )
        )
        self.mean, self.covariance = self._shared_kalman.initiate(measurement)
        self.state = TrackState.TRACKED
        self.is_activated = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.tracklet_len = 0

    def update(self, detection: ByteTrackDetection | _STrack, frame_id: int) -> None:
        assert self.mean is not None and self.covariance is not None
        if isinstance(detection, _STrack):
            box = detection.tlbr
            score = detection.score
            class_id = detection.class_id
            label = detection.label
        else:
            box = np.asarray(
                [detection.x1, detection.y1, detection.x2, detection.y2], dtype=np.float64
            )
            score = detection.confidence
            class_id = detection.class_id
            label = detection.label
        measurement = self._xywh_to_measurement(box)
        self.mean, self.covariance = self._shared_kalman.update(
            self.mean, self.covariance, measurement
        )
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.state = TrackState.TRACKED
        self.is_activated = True
        self.score = float(score)
        self._class_history.append((str(label), int(class_id), float(score)))
        if len(self._class_history) > 8:
            del self._class_history[: len(self._class_history) - 8]
        label_votes: dict[str, float] = {}
        class_votes: dict[int, float] = {}
        for history_label, history_class, history_confidence in self._class_history:
            weight = max(float(history_confidence), 0.01)
            label_votes[history_label] = label_votes.get(history_label, 0.0) + weight
            class_votes[history_class] = class_votes.get(history_class, 0.0) + weight
        self.label = max(
            label_votes,
            key=lambda candidate: (label_votes[candidate], candidate == self.label),
        )
        self.class_id = max(
            class_votes,
            key=lambda candidate: (class_votes[candidate], candidate == self.class_id),
        )

    def reactivate(self, detection: ByteTrackDetection | _STrack, frame_id: int) -> None:
        self.update(detection, frame_id)
        self.tracklet_len = 0

    def mark_lost(self) -> None:
        self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED

    @staticmethod
    def multi_predict(tracks: list[_STrack]) -> None:
        for track in tracks:
            if track.mean is None or track.covariance is None:
                continue
            predicted_mean = track.mean.copy()
            predicted_mean[7] = 0.0 if track.state != TrackState.TRACKED else predicted_mean[7]
            track.mean, track.covariance = _STrack._shared_kalman.predict(
                predicted_mean, track.covariance
            )


def _joint_stracks(
    first: list[_STrack],
    second: list[_STrack],
) -> list[_STrack]:
    seen = {track.track_id for track in first}
    merged = list(first)
    for track in second:
        if track.track_id not in seen:
            seen.add(track.track_id)
            merged.append(track)
    return merged


def _sub_stracks(first: list[_STrack], second: list[_STrack]) -> list[_STrack]:
    remove_ids = {track.track_id for track in second}
    return [track for track in first if track.track_id not in remove_ids]


def _remove_duplicates(
    tracked: list[_STrack],
    lost: list[_STrack],
) -> tuple[list[_STrack], list[_STrack]]:
    if not tracked or not lost:
        return tracked, lost
    distances = _iou_distance(tracked, lost)
    duplicate_tracked: set[int] = set()
    duplicate_lost: set[int] = set()
    for row, col in zip(*np.where(distances < 0.15), strict=True):
        tracked_age = tracked[row].frame_id - tracked[row].start_frame
        lost_age = lost[col].frame_id - lost[col].start_frame
        if tracked_age > lost_age:
            duplicate_lost.add(col)
        else:
            duplicate_tracked.add(row)
    return (
        [track for index, track in enumerate(tracked) if index not in duplicate_tracked],
        [track for index, track in enumerate(lost) if index not in duplicate_lost],
    )


class ByteTrackTracker:
    """Standalone ByteTrack-style tracker.

    The tracker accepts project detections and returns active tracks with stable
    numeric IDs. It uses two-stage IoU association: first with high-score
    detections, then with low-score detections.
    """

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.35,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        # Minimum confidence for a detection to start a tentative track.
        # ``new_track_thresh`` may be below ``track_high_thresh`` so that stable
        # lower-confidence objects can be tracked; such tentative tracks still
        # need a second matching detection before they are reported.
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.frame_rate = int(frame_rate)
        self.max_time_lost = max(1, int(self.frame_rate / 30.0 * int(track_buffer)))
        self.frame_id = 0
        self._next_id = 0
        self.tracked_stracks: list[_STrack] = []
        self.lost_stracks: list[_STrack] = []
        self.removed_stracks: list[_STrack] = []
        self.stats: dict[str, int] = {}
        self._reset_stats()

    def _reset_stats(self) -> None:
        self.stats = {
            "frames": 0,
            "detections_total": 0,
            "detections_high": 0,
            "detections_low": 0,
            "detections_below_low": 0,
            "tracks_created": 0,
            "tracks_activated": 0,
            "tracks_lost": 0,
            "tracks_refound": 0,
            "tracks_removed": 0,
            "tentative_removed": 0,
            "duplicates_removed": 0,
            "detections_invalid": 0,
        }

    def diagnostics(self) -> dict[str, int]:
        """Return a copy of the cumulative tracker counters."""
        return dict(self.stats)

    def _next_track_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def reset(self) -> None:
        self.frame_id = 0
        self._next_id = 0
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        self._reset_stats()

    @staticmethod
    def _is_valid_detection(det: ByteTrackDetection) -> bool:
        values = (det.x1, det.y1, det.x2, det.y2, det.confidence)
        if not all(math.isfinite(float(value)) for value in values):
            return False
        return det.x2 > det.x1 and det.y2 > det.y1 and det.confidence >= 0.0

    def update(self, detections: list[ByteTrackDetection]) -> list[ByteTrackOutput]:
        self.frame_id += 1
        activated: list[_STrack] = []
        refound: list[_STrack] = []
        lost_now: list[_STrack] = []
        removed_now: list[_STrack] = []

        valid_detections = [det for det in detections if self._is_valid_detection(det)]
        self.stats["detections_invalid"] += len(detections) - len(valid_detections)
        detections = valid_detections
        high_detections = [det for det in detections if det.confidence >= self.track_high_thresh]
        low_detections = [
            det
            for det in detections
            if self.track_low_thresh <= det.confidence < self.track_high_thresh
        ]
        self.stats["frames"] += 1
        self.stats["detections_total"] += len(detections)
        self.stats["detections_high"] += len(high_detections)
        self.stats["detections_low"] += len(low_detections)
        self.stats["detections_below_low"] += (
            len(detections) - len(high_detections) - len(low_detections)
        )
        high_stracks = [_STrack(det) for det in high_detections]
        low_stracks = [_STrack(det) for det in low_detections]

        unconfirmed = [track for track in self.tracked_stracks if not track.is_activated]
        tracked = [track for track in self.tracked_stracks if track.is_activated]

        pooled = _joint_stracks(tracked, self.lost_stracks)
        _STrack.multi_predict(pooled)

        distances = _iou_distance(pooled, high_stracks)
        distances = _fuse_score(distances, high_stracks)
        matches, unmatched_pool, unmatched_high = _linear_assignment(distances, self.match_thresh)
        for track_index, detection_index in matches:
            track = pooled[int(track_index)]
            detection = high_stracks[int(detection_index)]
            if track.state == TrackState.TRACKED:
                track.update(detection, self.frame_id)
                activated.append(track)
            else:
                track.reactivate(detection, self.frame_id)
                refound.append(track)
                self.stats["tracks_refound"] += 1

        remaining_tracked = [
            pooled[int(index)]
            for index in unmatched_pool
            if pooled[int(index)].state == TrackState.TRACKED
        ]
        distances = _iou_distance(remaining_tracked, low_stracks)
        matches, unmatched_remaining, unmatched_low = _linear_assignment(distances, 0.5)
        for track_index, detection_index in matches:
            track = remaining_tracked[int(track_index)]
            detection = low_stracks[int(detection_index)]
            if track.state == TrackState.TRACKED:
                track.update(detection, self.frame_id)
                activated.append(track)
            else:
                track.reactivate(detection, self.frame_id)
                refound.append(track)
                self.stats["tracks_refound"] += 1
        for index in unmatched_remaining:
            track = remaining_tracked[int(index)]
            if track.state != TrackState.LOST:
                track.mark_lost()
                lost_now.append(track)
                self.stats["tracks_lost"] += 1

        remaining_high = [high_stracks[int(index)] for index in unmatched_high]
        # A tentative track can be confirmed by any unused detection at or above
        # the new-track threshold, including lower-confidence detections when
        # new_track_thresh < track_high_thresh.
        init_low = [
            low_stracks[int(index)]
            for index in unmatched_low
            if low_stracks[int(index)].score >= self.new_track_thresh
        ]
        confirmation_pool = sorted(
            remaining_high + init_low, key=lambda item: item.score, reverse=True
        )
        distances = _iou_distance(unconfirmed, confirmation_pool)
        distances = _fuse_score(distances, confirmation_pool)
        matches, unmatched_unconfirmed, unmatched_confirmation = _linear_assignment(distances, 0.7)
        for track_index, detection_index in matches:
            track = unconfirmed[int(track_index)]
            detection = confirmation_pool[int(detection_index)]
            track.update(detection, self.frame_id)
            activated.append(track)
            if track.is_activated:
                self.stats["tracks_activated"] += 1
        for index in unmatched_unconfirmed:
            track = unconfirmed[int(index)]
            track.mark_removed()
            removed_now.append(track)
            self.stats["tentative_removed"] += 1

        init_candidates = [
            confirmation_pool[int(index)]
            for index in unmatched_confirmation
            if confirmation_pool[int(index)].score >= self.new_track_thresh
        ]
        for detection in init_candidates:
            track = _STrack(
                ByteTrackDetection(
                    x1=float(detection.tlbr[0]),
                    y1=float(detection.tlbr[1]),
                    x2=float(detection.tlbr[2]),
                    y2=float(detection.tlbr[3]),
                    confidence=detection.score,
                    class_id=detection.class_id,
                    label=detection.label,
                )
            )
            track.activate(self.frame_id, self._next_track_id())
            activated.append(track)
            self.stats["tracks_created"] += 1
            if track.is_activated:
                self.stats["tracks_activated"] += 1

        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_now.append(track)
                self.stats["tracks_removed"] += 1

        tracked = [track for track in self.tracked_stracks if track.state == TrackState.TRACKED]
        tracked = _joint_stracks(tracked, activated)
        tracked = _joint_stracks(tracked, refound)
        lost = _sub_stracks(self.lost_stracks, tracked)
        lost.extend(lost_now)
        # Drop tracks removed in this frame before the next update, so a removed
        # track cannot be revived by a detection one frame later.
        lost = _sub_stracks(lost, removed_now)
        self.removed_stracks.extend(removed_now)
        before_dedup = len(tracked) + len(lost)
        tracked, lost = _remove_duplicates(tracked, lost)
        self.stats["duplicates_removed"] += before_dedup - (len(tracked) + len(lost))
        self.tracked_stracks = tracked
        self.lost_stracks = lost

        outputs: list[ByteTrackOutput] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                continue
            box = track.tlbr
            outputs.append(
                ByteTrackOutput(
                    track_id=track.track_id,
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    confidence=float(track.score),
                    class_id=int(track.class_id),
                    label=str(track.label),
                )
            )
        return outputs
