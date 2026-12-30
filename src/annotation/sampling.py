"""Reproducible stratified sampling helpers for ground-truth validation frames.

The helpers in this module select frame indices from a video. They are pure
functions of the video length, the requested count, and a random seed, so the
same inputs always produce the same indices. They do not read videos or run
models.
"""

from __future__ import annotations

import random


def sample_frame_indices(
    total_frames: int,
    count: int,
    seed: int,
    *,
    min_gap: int = 30,
) -> list[int]:
    """Return ``count`` reproducible, temporally stratified frame indices.

    The video duration is split into ``count`` equal temporal bins and one
    frame is drawn from each bin. A minimum gap between consecutive selected
    frames avoids nearly identical neighbouring frames. When the requested gap
    cannot be satisfied (for example in very short videos), it is relaxed
    progressively until ``count`` distinct frames can be selected.
    """
    if total_frames <= 0 or count <= 0:
        return []
    count = min(int(count), int(total_frames))
    if count <= 0:
        return []

    rng = random.Random(int(seed))

    def _select(gap: int) -> list[int]:
        selected: list[int] = []
        bin_size = max(1.0, total_frames / count)
        for i in range(count):
            lo = int(i * bin_size)
            hi = int((i + 1) * bin_size)
            hi = max(lo + 1, min(hi, total_frames))
            pool = list(range(lo, hi))
            if selected and gap > 0:
                pool = [value for value in pool if value - selected[-1] >= gap]
            if not pool:
                pool = list(range(lo, hi))
            if not pool:
                continue
            choice = rng.choice(pool)
            selected.append(choice)
        # Remove accidental duplicates while preserving order.
        unique: list[int] = []
        seen: set[int] = set()
        for value in selected:
            if value in seen:
                continue
            seen.add(value)
            unique.append(value)
        return unique

    gap = max(0, int(min_gap))
    selected = _select(gap)
    while len(selected) < count and gap > 0:
        gap -= 1
        rng = random.Random(int(seed))
        selected = _select(gap)

    # Final fill from any unused index if stratification could not fill.
    if len(selected) < count:
        used = set(selected)
        remaining = [value for value in range(total_frames) if value not in used]
        rng.shuffle(remaining)
        for value in remaining:
            if len(selected) >= count:
                break
            selected.append(value)
        selected = sorted(set(selected))

    selected = sorted(set(selected))[:count]
    return selected
