"""Centralized configuration for VisionTrack AI.

All settings have safe CPU-friendly defaults. Values can be overridden with
environment variables (see ``.env.example``) or a local ``.env`` file.
Relative paths always resolve from the project root, so the project stays
portable across machines and operating systems.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.exceptions import ConfigurationError

# Repository root, derived from this file: <root>/config/settings.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_FORMATS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
VIDEO_FORMATS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")

OUTPUT_SUBDIRECTORIES: tuple[str, ...] = ("images", "videos", "reports", "logs")

_VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_DEVICE_PATTERN = re.compile(r"^(cpu|cuda(:\d+)?|mps)$")


def _resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to the project root without requiring it to exist."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _parse_bool(value: str, name: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ConfigurationError(f"{name} must be a boolean value, got: {value!r}")


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read a simple KEY=VALUE `.env` file. Existing environment variables win."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class TrackingSettings:
    """ByteTrack parameters. Used by the tracker in a later phase."""

    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.35
    track_buffer: int = 30
    match_thresh: float = 0.8
    frame_rate: int = 30

    def validate(self) -> None:
        """Raise ConfigurationError when a tracking value is out of range."""
        for name in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"{name} must be between 0.0 and 1.0, got {value}")
        if self.track_low_thresh > self.track_high_thresh:
            raise ConfigurationError("track_low_thresh must not be greater than track_high_thresh")
        if self.track_buffer < 1:
            raise ConfigurationError(f"track_buffer must be at least 1, got {self.track_buffer}")
        if self.frame_rate < 1:
            raise ConfigurationError(f"frame_rate must be at least 1, got {self.frame_rate}")


@dataclass(frozen=True)
class LoggingSettings:
    """Logging configuration for the application."""

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    log_to_file: bool = True
    log_filename: str = "visiontrack.log"

    def validate(self) -> None:
        """Raise ConfigurationError when a logging value is invalid."""
        if self.level.upper() not in _VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"log level must be one of {', '.join(_VALID_LOG_LEVELS)}, got {self.level!r}"
            )
        if not self.format:
            raise ConfigurationError("log format must not be empty")
        if self.log_to_file and Path(self.log_filename).name != self.log_filename:
            raise ConfigurationError(
                f"log_filename must be a plain file name, got {self.log_filename!r}"
            )


@dataclass(frozen=True)
class Settings:
    """Application settings with validated, CPU-safe defaults."""

    model_name: str = "rf-detr-nano.pth"
    models_dir: Path = PROJECT_ROOT / "models"
    model_path_override: Path | None = None
    device: str = "cpu"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    detector_backend: str = "rf_detr"
    rtdetr_model_dir: Path = (
        PROJECT_ROOT
        / "evaluation"
        / "real_world_annotation"
        / "results"
        / "experiment_06_rtdetrv2"
        / "model"
    )
    rtdetr_confidence_threshold: float = 0.5
    rtdetr_allowed_classes: tuple[str, ...] = ("person", "car")
    # Optional explicit target classes for the road-user application. Empty means
    # keep all classes returned by the detector. Set VT_TARGET_CLASSES=person,car,...
    # to keep only those labels (for example to drop browser-UI false positives).
    target_classes: tuple[str, ...] = ()
    image_formats: tuple[str, ...] = field(default_factory=lambda: IMAGE_FORMATS)
    video_formats: tuple[str, ...] = field(default_factory=lambda: VIDEO_FORMATS)
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    evaluation_dir: Path = PROJECT_ROOT / "evaluation"
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    @property
    def model_path(self) -> Path:
        """Path to the model weights. Uses the override when set."""
        if self.model_path_override is not None:
            return self.model_path_override
        return self.models_dir / self.model_name

    @property
    def log_dir(self) -> Path:
        """Directory for log files."""
        return self.outputs_dir / "logs"

    @property
    def log_file(self) -> Path:
        """Path to the main log file."""
        return self.log_dir / self.logging.log_filename

    @property
    def image_output_dir(self) -> Path:
        """Directory for processed images."""
        return self.outputs_dir / "images"

    @property
    def video_output_dir(self) -> Path:
        """Directory for processed videos."""
        return self.outputs_dir / "videos"

    @property
    def report_output_dir(self) -> Path:
        """Directory for reports and analytics exports."""
        return self.outputs_dir / "reports"

    @property
    def all_output_dirs(self) -> tuple[Path, ...]:
        """All directories that the application writes to."""
        return (
            self.outputs_dir,
            self.image_output_dir,
            self.video_output_dir,
            self.report_output_dir,
            self.log_dir,
        )

    def validate(self) -> None:
        """Validate all settings. Raises ConfigurationError on invalid values."""
        if not self.model_name.strip():
            raise ConfigurationError("model_name must not be empty")
        if self.model_path_override is not None and self.model_path_override.suffix == "":
            raise ConfigurationError(
                f"model_path must include a file name, got {self.model_path_override}"
            )
        if not isinstance(self.device, str) or not _DEVICE_PATTERN.match(self.device):
            raise ConfigurationError(
                f"device must be 'cpu', 'cuda', 'cuda:<index>', or 'mps', got {self.device!r}"
            )
        for name in ("confidence_threshold", "iou_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"{name} must be between 0.0 and 1.0, got {value}")
        for name in ("image_formats", "video_formats"):
            formats = getattr(self, name)
            if not formats:
                raise ConfigurationError(f"{name} must not be empty")
            for fmt in formats:
                if not fmt.startswith(".") or fmt != fmt.lower():
                    raise ConfigurationError(
                        f"{name} entries must be lowercase with a leading dot, got {fmt!r}"
                    )
        if self.detector_backend not in ("rf_detr", "rtdetr"):
            raise ConfigurationError(
                f"detector_backend must be 'rf_detr' or 'rtdetr', got {self.detector_backend!r}"
            )
        if not 0.0 <= self.rtdetr_confidence_threshold <= 1.0:
            raise ConfigurationError(
                f"rtdetr_confidence_threshold must be between 0.0 and 1.0, "
                f"got {self.rtdetr_confidence_threshold}"
            )
        if not self.rtdetr_allowed_classes:
            raise ConfigurationError("rtdetr_allowed_classes must not be empty")
        for label in self.target_classes:
            if not isinstance(label, str) or not label.strip():
                raise ConfigurationError(
                    f"target_classes entries must be non-empty strings, got {label!r}"
                )
        self.tracking.validate()
        self.logging.validate()

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        project_root: Path = PROJECT_ROOT,
    ) -> Settings:
        """Build settings from environment variables, falling back to defaults."""
        env: Mapping[str, str] = os.environ if environ is None else environ
        root = project_root.resolve()

        def get(key: str, default: str | None = None) -> str | None:
            value = env.get(key)
            if value is None or value == "":
                return default
            return value

        def get_float(key: str, default: float) -> float:
            raw = get(key)
            if raw is None:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ConfigurationError(f"{key} must be a number, got {raw!r}") from exc

        def get_int(key: str, default: int) -> int:
            raw = get(key)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ConfigurationError(f"{key} must be an integer, got {raw!r}") from exc

        model_path_raw = get("VT_MODEL_PATH")
        log_to_file_raw = get("VT_LOG_TO_FILE")
        tracking = TrackingSettings(
            track_high_thresh=get_float("VT_TRACK_HIGH_THRESH", 0.5),
            track_low_thresh=get_float("VT_TRACK_LOW_THRESH", 0.1),
            new_track_thresh=get_float("VT_NEW_TRACK_THRESH", 0.35),
            track_buffer=get_int("VT_TRACK_BUFFER", 30),
            match_thresh=get_float("VT_MATCH_THRESH", 0.8),
            frame_rate=get_int("VT_FRAME_RATE", 30),
        )
        logging_settings = LoggingSettings(
            level=(get("VT_LOG_LEVEL", "INFO") or "INFO").upper(),
            log_to_file=(
                _parse_bool(log_to_file_raw, "VT_LOG_TO_FILE")
                if log_to_file_raw is not None
                else True
            ),
        )
        detector_backend = get("VT_DETECTOR_BACKEND", "rf_detr") or "rf_detr"
        rtdetr_model_dir_raw = get("VT_RTDETR_MODEL_DIR")
        rtdetr_allowed_raw = get("VT_RTDETR_ALLOWED_CLASSES", "person,car") or "person,car"
        rtdetr_allowed_classes = tuple(
            item.strip() for item in rtdetr_allowed_raw.split(",") if item.strip()
        )
        target_raw = get("VT_TARGET_CLASSES", "") or ""
        target_classes = tuple(
            item.strip().lower() for item in target_raw.split(",") if item.strip()
        )
        settings = cls(
            model_name=get("VT_MODEL_NAME", "rf-detr-nano.pth") or "rf-detr-nano.pth",
            models_dir=_resolve_path(get("VT_MODELS_DIR", "models") or "models", root),
            model_path_override=(
                _resolve_path(model_path_raw, root) if model_path_raw is not None else None
            ),
            device=get("VT_DEVICE", "cpu") or "cpu",
            confidence_threshold=get_float("VT_CONFIDENCE_THRESHOLD", 0.25),
            iou_threshold=get_float("VT_IOU_THRESHOLD", 0.45),
            detector_backend=detector_backend,
            rtdetr_model_dir=(
                _resolve_path(rtdetr_model_dir_raw, root)
                if rtdetr_model_dir_raw is not None
                else (
                    PROJECT_ROOT
                    / "evaluation"
                    / "real_world_annotation"
                    / "results"
                    / "experiment_06_rtdetrv2"
                    / "model"
                )
            ),
            rtdetr_confidence_threshold=get_float("VT_RTDETR_CONFIDENCE_THRESHOLD", 0.5),
            rtdetr_allowed_classes=rtdetr_allowed_classes or ("person", "car"),
            target_classes=target_classes,
            project_root=root,
            data_dir=_resolve_path(get("VT_DATA_DIR", "data") or "data", root),
            outputs_dir=_resolve_path(get("VT_OUTPUT_DIR", "outputs") or "outputs", root),
            evaluation_dir=root / "evaluation",
            tracking=tracking,
            logging=logging_settings,
        )
        settings.validate()
        return settings


def load_settings(
    dotenv_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from defaults, an optional `.env` file, and the environment.

    Precedence: explicit ``environ`` > process environment > `.env` file > defaults.
    """
    root = PROJECT_ROOT
    merged: dict[str, str] = {}
    env_file = root / ".env" if dotenv_path is None else Path(dotenv_path)
    merged.update(_read_dotenv(env_file))
    merged.update(os.environ)
    if environ is not None:
        merged.update(environ)
    return Settings.from_env(merged, project_root=root)


def format_settings_summary(settings: Settings) -> dict[str, Any]:
    """Return a JSON-friendly dictionary that describes the active settings."""
    return {
        "model_name": settings.model_name,
        "model_path": str(settings.model_path),
        "device": settings.device,
        "confidence_threshold": settings.confidence_threshold,
        "iou_threshold": settings.iou_threshold,
        "detector_backend": settings.detector_backend,
        "target_classes": list(settings.target_classes),
        "outputs_dir": str(settings.outputs_dir),
        "log_file": str(settings.log_file),
        "log_level": settings.logging.level,
        "image_formats": list(settings.image_formats),
        "video_formats": list(settings.video_formats),
    }
