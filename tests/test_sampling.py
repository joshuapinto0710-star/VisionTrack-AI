from src.annotation.sampling import sample_frame_indices


def test_sampling_reproducible() -> None:
    a = sample_frame_indices(1000, 25, 2026)
    b = sample_frame_indices(1000, 25, 2026)
    assert a == b


def test_sampling_count_and_range() -> None:
    indices = sample_frame_indices(500, 25, 7)
    assert len(indices) == 25
    assert all(0 <= i < 500 for i in indices)
    assert len(set(indices)) == 25


def test_sampling_sorted() -> None:
    indices = sample_frame_indices(1000, 10, 1)
    assert indices == sorted(indices)


def test_sampling_small_video() -> None:
    indices = sample_frame_indices(20, 5, 42)
    assert len(indices) == 5
    assert len(set(indices)) == 5
