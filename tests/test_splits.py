"""Tests for recording-grouped train/validation/test splitting."""

from __future__ import annotations

import pytest

from src.evaluation.splits import recording_grouped_split


def _records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for recording_index in range(6):
        for frame in range(4):
            records.append(
                {
                    "recording_id": f"rec-{recording_index}",
                    "timestamp": recording_index * 100.0 + frame,
                    "frame": frame,
                }
            )
    return records


def test_split_keeps_each_recording_in_one_split() -> None:
    records = _records()
    result = recording_grouped_split(records, train_ratio=0.6, validation_ratio=0.2)
    assert len(result.train) + len(result.validation) + len(result.test) == len(records)

    train_ids = {record["recording_id"] for record in result.train}
    validation_ids = {record["recording_id"] for record in result.validation}
    test_ids = {record["recording_id"] for record in result.test}
    assert train_ids and validation_ids and test_ids
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)


def test_temporal_split_orders_recordings_by_time() -> None:
    records = _records()
    result = recording_grouped_split(records, temporal=True, train_ratio=0.6, validation_ratio=0.2)
    train_max = max(record["timestamp"] for record in result.train)
    validation_min = min(record["timestamp"] for record in result.validation)
    validation_max = max(record["timestamp"] for record in result.validation)
    test_min = min(record["timestamp"] for record in result.test)
    assert train_max < validation_min
    assert validation_max < test_min


def test_random_grouped_split_is_deterministic_with_seed() -> None:
    records = _records()
    first = recording_grouped_split(records, temporal=False, seed=7)
    second = recording_grouped_split(records, temporal=False, seed=7)
    assert first == second
    assert {r["recording_id"] for r in first.train}.isdisjoint(
        {r["recording_id"] for r in first.test}
    )


def test_single_recording_stays_in_train() -> None:
    records = [
        {"recording_id": "only", "timestamp": float(index), "frame": index} for index in range(5)
    ]
    result = recording_grouped_split(records)
    assert len(result.train) == 5
    assert result.validation == () and result.test == ()


def test_invalid_inputs_raise() -> None:
    records = _records()
    with pytest.raises(ValueError, match="recording_id"):
        recording_grouped_split([{"timestamp": 1.0}])
    with pytest.raises(ValueError, match="timestamp"):
        recording_grouped_split([{"recording_id": "a"}])
    with pytest.raises(ValueError, match="train_ratio"):
        recording_grouped_split(records, train_ratio=0.0)
    with pytest.raises(ValueError, match="validation_ratio"):
        recording_grouped_split(records, validation_ratio=-0.1)
    with pytest.raises(ValueError, match="less than 1"):
        recording_grouped_split(records, train_ratio=0.9, validation_ratio=0.2)
