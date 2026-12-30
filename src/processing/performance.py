"""Performance presets for VisionTrack AI.

Provides named presets that adjust detection confidence and tracking
parameters for different use cases. Presets never change the detector model
or silently reduce accuracy-critical settings without documentation.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import Settings


@dataclass(frozen=True)
class PerformancePreset:
    """A named set of performance-oriented settings."""

    name: str
    description: str
    confidence_threshold: float
    iou_threshold: float
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    track_buffer: int
    max_frames: int | None = None


PRESETS: dict[str, PerformancePreset] = {
    "accuracy": PerformancePreset(
        name="accuracy",
        description="Favour detection accuracy. Lower confidence threshold, larger track buffer.",
        confidence_threshold=0.20,
        iou_threshold=0.45,
        track_high_thresh=0.45,
        track_low_thresh=0.08,
        new_track_thresh=0.30,
        track_buffer=45,
    ),
    "balanced": PerformancePreset(
        name="balanced",
        description="Default balance between accuracy and speed.",
        confidence_threshold=0.25,
        iou_threshold=0.45,
        track_high_thresh=0.50,
        track_low_thresh=0.10,
        new_track_thresh=0.35,
        track_buffer=30,
    ),
    "speed": PerformancePreset(
        name="speed",
        description="Favour processing speed. Higher confidence threshold, smaller track buffer.",
        confidence_threshold=0.40,
        iou_threshold=0.50,
        track_high_thresh=0.55,
        track_low_thresh=0.15,
        new_track_thresh=0.45,
        track_buffer=15,
    ),
}


def get_preset(name: str) -> PerformancePreset:
    """Return a named preset. Raises ValueError for unknown names."""
    if name not in PRESETS:
        raise ValueError(f"Unknown performance preset: {name!r}. Available: {sorted(PRESETS)}")
    return PRESETS[name]


def apply_preset(settings: Settings, preset_name: str) -> Settings:
    """Return a copy of settings with the preset applied."""
    from dataclasses import replace

    preset = get_preset(preset_name)
    updated_tracking = settings.tracking.__class__(
        track_high_thresh=preset.track_high_thresh,
        track_low_thresh=preset.track_low_thresh,
        new_track_thresh=preset.new_track_thresh,
        track_buffer=preset.track_buffer,
        match_thresh=settings.tracking.match_thresh,
        frame_rate=settings.tracking.frame_rate,
    )
    updated = replace(
        settings,
        confidence_threshold=preset.confidence_threshold,
        iou_threshold=preset.iou_threshold,
        tracking=updated_tracking,
    )
    updated.validate()
    return updated


def list_presets() -> list[str]:
    return sorted(PRESETS.keys())
