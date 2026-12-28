"""Tests for manual ground-truth annotation loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.ground_truth import (
    GroundTruthDataset,
    ValidationError,
    counting_ground_truth,
    detection_ground_truth_for_frame,
    load_ground_truth,
    tracking_ground_truth_frames,
)
from src.evaluation.metrics import evaluate_detections, evaluate_tracking


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_valid_ground_truth(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "video": "sample.mp4",
        "width": 64,
        "height": 48,
        "fps": 25.0,
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {
                        "object_id": 1,
                        "label": "person",
                        "box": [1, 2, 10, 20],
                        "crossing": "in",
                    },
                    {
                        "object_id": 2,
                        "label": "car",
                        "box": [20, 20, 40, 40],
                    },
                ],
            },
            {
                "frame_index": 1,
                "annotations": [],
            },
        ],
    }
    path = _write_json(tmp_path / "ground_truth.json", payload)

    dataset = load_ground_truth(path)

    assert isinstance(dataset, GroundTruthDataset)
    assert dataset.schema_version == "1.0"
    assert dataset.video == "sample.mp4"
    assert dataset.width == 64
    assert dataset.height == 48
    assert dataset.fps == 25.0
    assert len(dataset.frames) == 2
    assert dataset.frames[0].frame_index == 0
    assert dataset.frames[0].annotations[0].object_id == 1
    assert dataset.frames[0].annotations[0].label == "person"
    assert dataset.frames[0].annotations[0].box == (1.0, 2.0, 10.0, 20.0)
    assert dataset.frames[0].annotations[0].crossing == "in"
    assert dataset.frames[1].annotations == ()


def test_missing_required_fields_raise_validation_error(tmp_path: Path) -> None:
    base = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {
                        "object_id": 1,
                        "label": "person",
                        "box": [1, 2, 10, 20],
                    }
                ],
            }
        ],
    }

    for removed_top_level in ("schema_version", "frames"):
        payload = dict(base)
        payload.pop(removed_top_level)
        path = _write_json(tmp_path / f"missing_{removed_top_level}.json", payload)
        with pytest.raises(ValidationError):
            load_ground_truth(path)

    payload = json.loads(json.dumps(base))
    payload["frames"][0]["annotations"][0].pop("label")
    path = _write_json(tmp_path / "missing_label.json", payload)
    with pytest.raises(ValidationError):
        load_ground_truth(path)


def test_invalid_box_raises_validation_error(tmp_path: Path) -> None:
    template = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {
                        "object_id": 1,
                        "label": "person",
                        "box": [1, 2, 10, 20],
                    }
                ],
            }
        ],
    }

    invalid_boxes = [
        [1, 2, 10],
        [1, 2, 10, 20, 30],
        [1, 2, "ten", 20],
        [10, 20, 1, 2],
        [1, 2, 1, 20],
        [-1, 2, 10, 20],
    ]
    for index, box in enumerate(invalid_boxes):
        payload = json.loads(json.dumps(template))
        payload["frames"][0]["annotations"][0]["box"] = box
        if "width" in payload:
            pass
        path = _write_json(tmp_path / f"invalid_box_{index}.json", payload)
        with pytest.raises(ValidationError):
            load_ground_truth(path)

    payload = json.loads(json.dumps(template))
    payload["width"] = 5
    payload["frames"][0]["annotations"][0]["box"] = [1, 2, 10, 20]
    path = _write_json(tmp_path / "box_outside_width.json", payload)
    with pytest.raises(ValidationError):
        load_ground_truth(path)


def test_duplicate_identity_in_same_frame_raises(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {"object_id": 1, "label": "person", "box": [1, 2, 10, 20]},
                    {"object_id": 1, "label": "person", "box": [30, 30, 40, 40]},
                ],
            }
        ],
    }
    path = _write_json(tmp_path / "duplicate.json", payload)

    with pytest.raises(ValidationError):
        load_ground_truth(path)


def test_duplicate_frame_index_raises(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "frames": [
            {"frame_index": 0, "annotations": []},
            {"frame_index": 0, "annotations": []},
        ],
    }
    path = _write_json(tmp_path / "duplicate_frame.json", payload)

    with pytest.raises(ValidationError):
        load_ground_truth(path)


def test_malformed_json_raises_validation_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_ground_truth(path)


def test_missing_file_raises_validation_error(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_ground_truth(tmp_path / "missing.json")


def test_conversion_helpers_feed_existing_metrics(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {"object_id": 1, "label": "person", "box": [0, 0, 10, 10]},
                ],
            },
            {
                "frame_index": 1,
                "annotations": [
                    {"object_id": 1, "label": "person", "box": [2, 2, 12, 12]},
                ],
            },
        ],
    }
    path = _write_json(tmp_path / "gt.json", payload)
    dataset = load_ground_truth(path)

    detection_result = evaluate_detections(
        [{"x1": 0, "y1": 0, "x2": 10, "y2": 10, "label": "person", "confidence": 0.9}],
        detection_ground_truth_for_frame(dataset, 0),
    )
    assert detection_result.true_positives == 1

    tracking_result = evaluate_tracking(
        tracking_ground_truth_frames(dataset),
        [[(1, 0, 0, 10, 10)], [(1, 2, 2, 12, 12)]],
    )
    assert tracking_result.true_positives == 2

    counting = counting_ground_truth(dataset)
    assert counting["total_unique_objects"] == 1
    assert counting["unique_counts"] == {"person": 1}


def test_crossing_direction_validation(tmp_path: Path) -> None:
    payload = {
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "annotations": [
                    {
                        "object_id": 1,
                        "label": "person",
                        "box": [1, 2, 10, 20],
                        "crossing": "sideways",
                    }
                ],
            }
        ],
    }
    path = _write_json(tmp_path / "bad_crossing.json", payload)

    with pytest.raises(ValidationError):
        load_ground_truth(path)
