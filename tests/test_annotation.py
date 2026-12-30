"""Tests for autonomous annotation generation and quality control."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.annotation.generator import (
    ANNOTATION_SOURCE_AI,
    generate_annotations_from_frames,
    generate_annotations_from_video,
)
from src.annotation.quality_control import check_annotations
from src.annotation.refinement import refine_annotations, refine_frame_annotations
from src.detection.detector import Detection


def _make_fake_detector(detections_by_frame):
    """Create a detector-like object returning canned detections."""

    class FakeDetector:
        settings = None

        def __init__(self):
            self._detections = detections_by_frame
            self._index = 0

        def detect(self, frame):
            from src.detection.detector import DetectionResult, ProcessingStatus

            dets = self._detections[self._index]
            self._index += 1
            return DetectionResult(
                image_path=None,
                image_width=frame.shape[1],
                image_height=frame.shape[0],
                detections=tuple(dets),
                inference_ms=1.0,
                model_name="fake-model",
                device="cpu",
                status=ProcessingStatus.SUCCESS if dets else ProcessingStatus.NO_DETECTIONS,
            )

    return FakeDetector()


def test_generate_annotations_from_frames_basic():
    dets = [
        [Detection(0, "person", 0.9, 10, 20, 30, 40)],
        [Detection(1, "car", 0.8, 5, 5, 25, 25)],
    ]
    detector = _make_fake_detector(dets)
    frames = [np.zeros((60, 80, 3), dtype=np.uint8) for _ in range(2)]
    frame_dicts, total = generate_annotations_from_frames(frames, detector, fps=10.0)
    assert total == 2
    assert len(frame_dicts) == 2
    assert frame_dicts[0]["annotations"][0]["label"] == "person"
    assert frame_dicts[0]["annotations"][0]["confidence"] == 0.9
    assert frame_dicts[0]["annotations"][0]["annotation_source"] == ANNOTATION_SOURCE_AI
    assert frame_dicts[0]["timestamp"] == 0.0
    assert frame_dicts[1]["timestamp"] == 0.1


def test_generate_annotations_from_frames_with_track_ids():
    dets = [[Detection(0, "person", 0.9, 10, 20, 30, 40)]]
    detector = _make_fake_detector(dets)
    frames = [np.zeros((60, 80, 3), dtype=np.uint8)]
    frame_dicts, total = generate_annotations_from_frames(frames, detector, track_ids=[[42]])
    assert frame_dicts[0]["annotations"][0]["track_id"] == 42
    assert frame_dicts[0]["annotations"][0]["object_id"] == 42


def test_generate_annotations_from_video(tmp_path: Path):
    import cv2

    video_path = tmp_path / "tiny.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 5.0, (32, 24))
    for _ in range(3):
        writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()

    dets = [[Detection(0, "person", 0.9, 1, 1, 10, 10)] for _ in range(3)]
    detector = _make_fake_detector(dets)

    out_path = tmp_path / "annotations.json"
    result = generate_annotations_from_video(video_path, detector=detector, output_path=out_path)
    assert result.frames_processed == 3
    assert result.total_annotations == 3
    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert payload["schema_version"] == "1.0"
    assert len(payload["frames"]) == 3
    assert payload["metadata"]["annotation_source"] == "ai_pseudo_label"
    assert "Not human-verified" in payload["metadata"]["warning"]


def test_quality_control_detects_invalid_box():
    frames = [
        {
            "frame_index": 0,
            "annotations": [
                {"label": "person", "box": [1, 2, 1, 5], "confidence": 0.9, "track_id": 1},
            ],
        }
    ]
    report = check_annotations(frames, width=100, height=100)
    assert not report.passed
    assert any(i.issue_type == "invalid_box" for i in report.issues)


def test_quality_control_detects_duplicate():
    frames = [
        {
            "frame_index": 0,
            "annotations": [
                {"label": "person", "box": [10, 10, 30, 30], "confidence": 0.9, "track_id": 1},
                {"label": "person", "box": [10, 10, 30, 30], "confidence": 0.85, "track_id": 2},
            ],
        }
    ]
    report = check_annotations(frames, width=100, height=100)
    assert any(i.issue_type == "duplicate_detection" for i in report.issues)


def test_quality_control_detects_missing_detection():
    frames = [
        {
            "frame_index": 0,
            "annotations": [
                {"label": "person", "box": [10, 10, 30, 30], "confidence": 0.9, "track_id": 1}
            ],
        },
        {"frame_index": 1, "annotations": []},
    ]
    report = check_annotations(frames, width=100, height=100)
    assert any(i.issue_type == "missing_detection" for i in report.issues)


def test_quality_control_detects_class_inconsistency():
    frames = [
        {
            "frame_index": 0,
            "annotations": [
                {"label": "person", "box": [10, 10, 30, 30], "confidence": 0.9, "track_id": 1}
            ],
        },
        {
            "frame_index": 1,
            "annotations": [
                {"label": "car", "box": [12, 12, 32, 32], "confidence": 0.9, "track_id": 1}
            ],
        },
    ]
    report = check_annotations(frames, width=100, height=100)
    assert any(i.issue_type == "class_inconsistency" for i in report.issues)


def test_quality_control_clean_passes():
    frames = [
        {
            "frame_index": 0,
            "annotations": [
                {"label": "person", "box": [10, 10, 30, 30], "confidence": 0.9, "track_id": 1}
            ],
        },
    ]
    report = check_annotations(frames, width=100, height=100)
    assert report.passed
    assert report.total_annotations == 1


def test_refine_frame_confirmed():
    original = [{"label": "person", "box": [10, 10, 30, 30], "confidence": 0.8}]
    secondary = [{"label": "person", "box": [12, 12, 32, 32], "confidence": 0.85}]
    result = refine_frame_annotations(original, secondary, frame_index=0)
    assert len(result.refined_annotations) == 1
    assert result.refined_annotations[0]["refinement"]["status"] == "confirmed"
    assert result.refined_annotations[0]["confidence"] == 0.85


def test_refine_frame_unconfirmed():
    original = [{"label": "person", "box": [10, 10, 30, 30], "confidence": 0.8}]
    secondary = []
    result = refine_frame_annotations(original, secondary, frame_index=0)
    assert result.refined_annotations[0]["refinement"]["status"] == "unconfirmed"


def test_refine_frame_secondary_added():
    original = []
    secondary = [{"label": "car", "box": [10, 10, 30, 30], "confidence": 0.9}]
    result = refine_frame_annotations(original, secondary, frame_index=0)
    assert len(result.refined_annotations) == 1
    assert result.refined_annotations[0]["refinement"]["status"] == "added_from_secondary"


def test_refine_annotations_multi_frame():
    original_frames = [
        {
            "frame_index": 0,
            "annotations": [{"label": "person", "box": [10, 10, 30, 30], "confidence": 0.8}],
        },
    ]
    secondary_frames = [
        {
            "frame_index": 0,
            "annotations": [{"label": "person", "box": [12, 12, 32, 32], "confidence": 0.85}],
        },
    ]
    payload = refine_annotations(original_frames, secondary_frames)
    assert len(payload["frames"]) == 1
    assert payload["metadata"]["primary_model"] == "primary"
