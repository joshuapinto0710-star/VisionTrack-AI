"""Persistent review state for the one-time human review workflow.

Each uncertain case gets a stable identifier. Decisions are saved to disk so
that review can resume after the application closes. Approved cases are never
re-requested unless explicitly invalidated.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REVIEW_STATUSES = ("unresolved", "approved", "corrected", "rejected", "auto_approved")


@dataclass
class ReviewCase:
    case_id: str
    video: str
    frame_index: int
    frame_path: str | None = None
    clip_path: str | None = None
    issue_type: str = "uncertain"
    uncertainty_reason: str = ""
    proposal: dict[str, Any] = field(default_factory=dict)
    ai_suggestion: str = ""
    status: str = "unresolved"
    reviewer: str | None = None
    reviewed_at: str | None = None
    corrected_annotation: dict[str, Any] | None = None
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewCase:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class ReviewQueue:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cases: list[ReviewCase] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.cases = [ReviewCase.from_dict(c) for c in raw.get("cases", [])]
            except (json.JSONDecodeError, OSError):
                self.cases = []

    def save(self) -> None:
        payload = {
            "schema_version": "1.0",
            "updated_at": datetime.now(UTC).isoformat(),
            "cases": [c.to_dict() for c in self.cases],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_case(self, case: ReviewCase) -> ReviewCase:
        # Avoid duplicate stable ids.
        if any(c.case_id == case.case_id for c in self.cases):
            return case
        self.cases.append(case)
        self.save()
        return case

    def get(self, case_id: str) -> ReviewCase | None:
        for c in self.cases:
            if c.case_id == case_id:
                return c
        return None

    def unresolved(self) -> list[ReviewCase]:
        return [c for c in self.cases if c.status == "unresolved"]

    def by_video(self, video: str) -> list[ReviewCase]:
        return [c for c in self.cases if c.video == video]

    def by_issue(self, issue_type: str) -> list[ReviewCase]:
        return [c for c in self.cases if c.issue_type == issue_type]

    def approve(self, case_id: str, reviewer: str | None = None) -> bool:
        c = self.get(case_id)
        if c is None or c.status != "unresolved":
            return False
        c.status = "approved"
        c.reviewer = reviewer
        c.reviewed_at = datetime.now(UTC).isoformat()
        c.corrected_annotation = c.proposal
        self.save()
        return True

    def correct(self, case_id: str, corrected: dict[str, Any], reviewer: str | None = None) -> bool:
        c = self.get(case_id)
        if c is None or c.status != "unresolved":
            return False
        c.status = "corrected"
        c.reviewer = reviewer
        c.reviewed_at = datetime.now(UTC).isoformat()
        c.corrected_annotation = corrected
        c.version += 1
        self.save()
        return True

    def reject(self, case_id: str, reviewer: str | None = None) -> bool:
        c = self.get(case_id)
        if c is None or c.status != "unresolved":
            return False
        c.status = "rejected"
        c.reviewer = reviewer
        c.reviewed_at = datetime.now(UTC).isoformat()
        c.corrected_annotation = None
        self.save()
        return True

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in REVIEW_STATUSES:
            out[s] = sum(1 for c in self.cases if c.status == s)
        out["total"] = len(self.cases)
        return out

    @staticmethod
    def make_id(video: str, frame_index: int, issue_type: str, extra: str = "") -> str:
        raw = f"{video}|{frame_index}|{issue_type}|{extra}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))
