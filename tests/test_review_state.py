import tempfile
from pathlib import Path

from src.annotation.review_state import ReviewCase, ReviewQueue


def test_review_queue_persistence() -> None:
    with tempfile.TemporaryDirectory() as d:
        qp = Path(d) / "q.json"
        q = ReviewQueue(qp)
        case = ReviewCase(case_id="c1", video="v.mp4", frame_index=5, issue_type="low_confidence")
        q.add_case(case)
        assert q.summary()["total"] == 1
        # Reload.
        q2 = ReviewQueue(qp)
        assert q2.get("c1") is not None
        assert q2.approve("c1", reviewer="tester")
        assert q2.get("c1").status == "approved"
        # Approved case not in unresolved.
        assert all(c.case_id != "c1" for c in q2.unresolved())
