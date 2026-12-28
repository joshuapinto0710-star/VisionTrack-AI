"""Tests for configuration defaults, environment loading, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import PROJECT_ROOT, LoggingSettings, Settings, TrackingSettings, load_settings
from src.exceptions import ConfigurationError


def test_defaults_are_cpu_friendly() -> None:
    settings = Settings()
    settings.validate()
    assert settings.device == "cpu"
    assert settings.model_name == "rf-detr-nano.pth"
    assert settings.confidence_threshold == 0.25
    assert settings.iou_threshold == 0.45
    assert ".jpg" in settings.image_formats
    assert ".png" in settings.image_formats
    assert ".mp4" in settings.video_formats
    assert settings.outputs_dir == PROJECT_ROOT / "outputs"
    assert settings.logging.level == "INFO"


def test_model_path_uses_models_dir_by_default() -> None:
    settings = Settings()
    assert settings.model_path == settings.models_dir / "rf-detr-nano.pth"


def test_model_path_override_wins() -> None:
    override = PROJECT_ROOT / "weights" / "custom.pth"
    settings = Settings(model_path_override=override)
    assert settings.model_path == override


def test_output_directories_live_under_outputs_dir() -> None:
    settings = Settings(outputs_dir=PROJECT_ROOT / "outputs")
    assert settings.image_output_dir.parent == settings.outputs_dir
    assert settings.video_output_dir.parent == settings.outputs_dir
    assert settings.report_output_dir.parent == settings.outputs_dir
    assert settings.log_dir.parent == settings.outputs_dir
    assert settings.log_dir in settings.all_output_dirs


def test_relative_paths_resolve_from_project_root() -> None:
    settings = Settings.from_env({"VT_OUTPUT_DIR": "custom_out", "VT_DATA_DIR": "custom_data"})
    assert settings.outputs_dir == (PROJECT_ROOT / "custom_out").resolve()
    assert settings.data_dir == (PROJECT_ROOT / "custom_data").resolve()


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:0", "mps"])
def test_valid_devices(device: str) -> None:
    Settings(device=device).validate()


@pytest.mark.parametrize("device", ["gpu", "cuda:", "CUDA", "tpu", ""])
def test_invalid_device_raises(device: str) -> None:
    with pytest.raises(ConfigurationError):
        Settings(device=device).validate()


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_threshold_out_of_range_raises(threshold: float) -> None:
    with pytest.raises(ConfigurationError):
        Settings(confidence_threshold=threshold).validate()
    with pytest.raises(ConfigurationError):
        Settings(iou_threshold=threshold).validate()


def test_empty_model_name_raises() -> None:
    with pytest.raises(ConfigurationError):
        Settings(model_name="   ").validate()


def test_invalid_formats_raise() -> None:
    with pytest.raises(ConfigurationError):
        Settings(image_formats=()).validate()
    with pytest.raises(ConfigurationError):
        Settings(video_formats=("mp4",)).validate()
    with pytest.raises(ConfigurationError):
        Settings(image_formats=(".JPG",)).validate()


def test_model_path_override_without_filename_raises() -> None:
    with pytest.raises(ConfigurationError):
        Settings(model_path_override=PROJECT_ROOT / "models").validate()


def test_tracking_validation() -> None:
    TrackingSettings().validate()
    with pytest.raises(ConfigurationError):
        TrackingSettings(track_low_thresh=0.9, track_high_thresh=0.5).validate()
    with pytest.raises(ConfigurationError):
        TrackingSettings(track_buffer=0).validate()
    with pytest.raises(ConfigurationError):
        TrackingSettings(frame_rate=0).validate()
    with pytest.raises(ConfigurationError):
        TrackingSettings(match_thresh=2.0).validate()


def test_logging_validation() -> None:
    LoggingSettings().validate()
    with pytest.raises(ConfigurationError):
        LoggingSettings(level="VERBOSE").validate()
    with pytest.raises(ConfigurationError):
        LoggingSettings(format="").validate()
    with pytest.raises(ConfigurationError):
        LoggingSettings(log_filename="../escape.log").validate()


def test_from_env_reads_all_values() -> None:
    settings = Settings.from_env(
        {
            "VT_MODEL_NAME": "custom-model.pth",
            "VT_DEVICE": "cpu",
            "VT_CONFIDENCE_THRESHOLD": "0.5",
            "VT_IOU_THRESHOLD": "0.6",
            "VT_TRACK_BUFFER": "15",
            "VT_LOG_LEVEL": "debug",
            "VT_LOG_TO_FILE": "false",
        }
    )
    assert settings.model_name == "custom-model.pth"
    assert settings.confidence_threshold == 0.5
    assert settings.iou_threshold == 0.6
    assert settings.tracking.track_buffer == 15
    assert settings.logging.level == "DEBUG"
    assert settings.logging.log_to_file is False


def test_from_env_rejects_bad_numbers() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VT_CONFIDENCE_THRESHOLD": "high"})
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VT_TRACK_BUFFER": "many"})
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VT_LOG_TO_FILE": "maybe"})


def test_from_env_validates_result() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VT_IOU_THRESHOLD": "1.5"})


def test_load_settings_precedence(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("VT_MODEL_NAME=from_dotenv.pt\nVT_LOG_LEVEL=WARNING\n", encoding="utf-8")
    env = {"VT_MODEL_NAME": "from_env.pt"}

    settings = load_settings(dotenv_path=dotenv, environ=env)

    assert settings.model_name == "from_env.pt"  # explicit env wins over .env
    assert settings.logging.level == "WARNING"  # .env value is kept when not overridden


def test_load_settings_without_env_file_uses_defaults() -> None:
    settings = load_settings(dotenv_path=Path("does-not-exist.env"), environ={})
    assert settings.model_name == "rf-detr-nano.pth"
    assert settings.device == "cpu"
