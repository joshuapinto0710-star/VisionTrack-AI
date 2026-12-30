import tempfile
from pathlib import Path

from src.annotation.verified_review import (
    SampledReviewStore,
    VerifiedAnnotation,
)


def test_verified_review_persistence() -> None:
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "store.json"
        store = SampledReviewStore(sp)
        record = store.add_frame("v.mp4", 10, width=100, height=80)
        assert record.status == "unreviewed"
        ann = VerifiedAnnotation(
            object_id=1, label="car", box=[1, 2, 10, 20], provenance="human_added"
        )
        store.save_annotations(record.review_id, [ann], reviewer="tester", status="reviewed")
        store2 = SampledReviewStore(sp)
        r2 = store2.get(record.review_id)
        assert r2 is not None
        assert r2.status == "reviewed"
        assert len(r2.annotations) == 1
        assert r2.annotations[0].provenance == "human_added"


def test_duplicate_frame_not_duplicated() -> None:
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "store.json"
        store = SampledReviewStore(sp)
        r1 = store.add_frame("v.mp4", 5)
        r2 = store.add_frame("v.mp4", 5)
        assert r1.review_id == r2.review_id
        assert len(store.records) == 1


def test_prevent_duplicate_review() -> None:
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "store.json"
        store = SampledReviewStore(sp)
        record = store.add_frame("v.mp4", 7)
        ann = VerifiedAnnotation(
            object_id=1, label="person", box=[1, 1, 5, 5], provenance="human_approved"
        )
        store.save_annotations(record.review_id, [ann], status="reviewed")
        # Attempt to overwrite when not allowed should fail.
        ok = store.save_annotations(record.review_id, [], status="reviewed", allow_overwrite=False)
        assert ok is False
        # Record retains original annotation.
        assert len(store.get(record.review_id).annotations) == 1


def test_missed_object_addition_and_correction() -> None:
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "store.json"
        store = SampledReviewStore(sp)
        record = store.add_frame("v.mp4", 3)
        anns = [
            VerifiedAnnotation(
                object_id=1, label="car", box=[1, 1, 10, 10], provenance="human_corrected"
            ),
            VerifiedAnnotation(
                object_id=2, label="person", box=[20, 20, 30, 30], provenance="human_added"
            ),
        ]
        store.save_annotations(record.review_id, anns, status="verified")
        loaded = store.get(record.review_id)
        assert len(loaded.annotations) == 2
        assert {a.provenance for a in loaded.annotations} == {"human_corrected", "human_added"}
