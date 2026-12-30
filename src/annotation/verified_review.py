"""Persistent review state for sampled human-verified ground-truth frames.

This module manages one review record per sampled frame. It is separate from
the uncertain-case review queue: each record holds the complete frame-level
annotation set, including AI suggestions and human decisions with provenance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REVIEW_STATUSES = ("unreviewed", "reviewed", "verified", "uncertain")
ANNOTATION_PROVENANCES = (
    "ai_proposal",
    "human_approved",
    "human_corrected",
    "human_added",
    "uncertain",
)


@dataclass
class VerifiedAnnotation:
    object_id: int
    label: str
    box: list[float]
    provenance: str = "ai_proposal"
    reviewer: str | None = None
    reviewed_at: str | None = None
    confidence: float | None = None
    notes: str | None = None
    source_proposal_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifiedAnnotation:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SampledFrameReview:
    review_id: str
    video: str
    frame_index: int
    frame_path: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    timestamp_seconds: float | None = None
    status: str = "unreviewed"
    reviewer: str | None = None
    reviewed_at: str | None = None
    ai_suggestions: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[VerifiedAnnotation] = field(default_factory=list)
    notes: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["annotations"] = [a.to_dict() for a in self.annotations]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SampledFrameReview:
        annotations_raw = data.get("annotations", []) or []
        annotations = [VerifiedAnnotation.from_dict(a) for a in annotations_raw]
        rest = {
            k: v for k, v in data.items() if k != "annotations" and k in cls.__dataclass_fields__
        }
        return cls(annotations=annotations, **rest)


class SampledReviewStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[SampledFrameReview] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self.records = [SampledFrameReview.from_dict(r) for r in raw.get("records", [])]
            except (json.JSONDecodeError, OSError):
                self.records = []

    def save(self) -> None:
        payload = {
            "schema_version": "1.0",
            "updated_at": datetime.now(UTC).isoformat(),
            "records": [r.to_dict() for r in self.records],
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def make_id(video: str, frame_index: int) -> str:
        import uuid

        raw = f"{video}|{frame_index}|sampled_ground_truth"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))

    def get(self, review_id: str) -> SampledFrameReview | None:
        for record in self.records:
            if record.review_id == review_id:
                return record
        return None

    def get_by_frame(self, video: str, frame_index: int) -> SampledFrameReview | None:
        for record in self.records:
            if record.video == video and record.frame_index == frame_index:
                return record
        return None

    def add_frame(
        self,
        video: str,
        frame_index: int,
        *,
        frame_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        timestamp_seconds: float | None = None,
        ai_suggestions: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SampledFrameReview:
        existing = self.get_by_frame(video, frame_index)
        if existing is not None:
            return existing
        record = SampledFrameReview(
            review_id=self.make_id(video, frame_index),
            video=video,
            frame_index=frame_index,
            frame_path=frame_path,
            width=width,
            height=height,
            fps=fps,
            timestamp_seconds=timestamp_seconds,
            ai_suggestions=list(ai_suggestions or []),
            metadata=dict(metadata or {}),
        )
        self.records.append(record)
        self.save()
        return record

    def unreviewed(self) -> list[SampledFrameReview]:
        return [r for r in self.records if r.status == "unreviewed"]

    def progress(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for status in REVIEW_STATUSES:
            out[status] = sum(1 for r in self.records if r.status == status)
        out["total"] = len(self.records)
        out["reviewed_total"] = sum(1 for r in self.records if r.status != "unreviewed")
        return out

    def save_annotations(
        self,
        review_id: str,
        annotations: list[VerifiedAnnotation],
        *,
        reviewer: str | None = None,
        status: str = "reviewed",
        notes: str | None = None,
        allow_overwrite: bool = True,
    ) -> bool:
        record = self.get(review_id)
        if record is None:
            return False
        if record.status != "unreviewed" and not allow_overwrite:
            return False
        record.annotations = list(annotations)
        record.status = status if status in REVIEW_STATUSES else "reviewed"
        record.reviewer = reviewer
        record.reviewed_at = datetime.now(UTC).isoformat()
        if notes is not None:
            record.notes = notes
        self.save()
        return True

    def mark_uncertain(self, review_id: str, *, reviewer: str | None = None) -> bool:
        record = self.get(review_id)
        if record is None:
            return False
        record.status = "uncertain"
        record.reviewer = reviewer
        record.reviewed_at = datetime.now(UTC).isoformat()
        self.save()
        return True
