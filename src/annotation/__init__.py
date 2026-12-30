"""Autonomous AI annotation generation and quality control for VisionTrack AI.

This package turns detector predictions (and optional tracker outputs) into
structured, versioned ground-truth-style annotation files without any manual
bounding-box editing. It also provides automated quality-control checks that
flag suspicious predictions instead of silently accepting them.

The generated annotations are AI pseudo-labels. They are NOT human-verified
ground truth and must never be reported as independent accuracy evidence.
"""

from src.annotation.generator import (
    ANNOTATION_SOURCE_AI,
    ANNOTATION_SOURCE_REFINED,
    AnnotationGenerationResult,
    AnnotationRecord,
    generate_annotations_from_frames,
    generate_annotations_from_video,
)
from src.annotation.quality_control import (
    QualityIssue,
    QualityReport,
    check_annotations,
)
from src.annotation.refinement import (
    refine_annotations,
    refine_frame_annotations,
)

__all__ = [
    "ANNOTATION_SOURCE_AI",
    "ANNOTATION_SOURCE_REFINED",
    "AnnotationGenerationResult",
    "AnnotationRecord",
    "QualityIssue",
    "QualityReport",
    "check_annotations",
    "generate_annotations_from_frames",
    "generate_annotations_from_video",
    "refine_annotations",
    "refine_frame_annotations",
]
