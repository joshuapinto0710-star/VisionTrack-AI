"""Recording-grouped train/validation/test splits.

Frames from one video recording are strongly correlated. A random per-frame
split would leak frames from the same recording across splits and overstate
generalization. This module assigns all frames of a recording to exactly one
split. With ``temporal=True`` (the default) recordings are ordered by their
earliest timestamp so train comes from earlier recordings and test from later
ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SplitResult:
    """Records assigned to train, validation, and test without group overlap."""

    train: tuple[dict[str, Any], ...]
    validation: tuple[dict[str, Any], ...]
    test: tuple[dict[str, Any], ...]


def recording_grouped_split(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "recording_id",
    timestamp_key: str = "timestamp",
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    seed: int = 42,
    temporal: bool = True,
) -> SplitResult:
    """Split records so every recording stays entirely in one split.

    Raises:
        ValueError: If ratios are invalid, a record lacks the group key, or
            temporal ordering is requested without a timestamp key.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    if validation_ratio < 0.0 or validation_ratio >= 1.0:
        raise ValueError("validation_ratio must be in [0, 1).")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be less than 1.")

    grouped: dict[Any, list[dict[str, Any]]] = {}
    for record in records:
        if group_key not in record or record[group_key] is None:
            raise ValueError(f"Every record must include a non-null {group_key!r}.")
        group = record[group_key]
        if temporal and (timestamp_key not in record or record[timestamp_key] is None):
            raise ValueError(
                f"Temporal splitting requires a non-null {timestamp_key!r} on every record."
            )
        grouped.setdefault(group, []).append(dict(record))

    if not grouped:
        return SplitResult(train=(), validation=(), test=())

    keys = sorted(grouped, key=str)
    if temporal:
        keys.sort(
            key=lambda key: (
                min(float(record[timestamp_key]) for record in grouped[key]),
                str(key),
            )
        )
    else:
        rng = np.random.default_rng(seed)
        keys = [keys[int(index)] for index in rng.permutation(len(keys))]

    n_groups = len(keys)
    if n_groups == 1:
        n_train, n_validation = 1, 0
    else:
        test_ratio = 1.0 - train_ratio - validation_ratio
        n_validation = max(1, round(n_groups * validation_ratio)) if validation_ratio > 0 else 0
        n_test = max(1, round(n_groups * test_ratio)) if test_ratio > 0 else 0
        while n_validation + n_test > n_groups - 1:
            if n_test >= n_validation and n_test > 0:
                n_test -= 1
            elif n_validation > 0:
                n_validation -= 1
            else:
                break
        n_train = n_groups - n_validation - n_test

    train_keys = keys[:n_train]
    validation_keys = keys[n_train : n_train + n_validation]
    test_keys = keys[n_train + n_validation :]

    def flatten(split_keys: Sequence[Any]) -> tuple[dict[str, Any], ...]:
        return tuple(record for key in split_keys for record in grouped[key])

    return SplitResult(
        train=flatten(train_keys),
        validation=flatten(validation_keys),
        test=flatten(test_keys),
    )
