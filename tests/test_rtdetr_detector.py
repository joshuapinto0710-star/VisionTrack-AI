"""Tests for the optional RT-DETRv2 detector."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

from config.settings import Settings
from src.detection.rtdetr_detector import RTDetrDetector, RTDetrLoadedModel
from src.exceptions import ConfigurationError, ModelError, ProcessingError, ValidationError
from src.processing.image_processor import get_detector, process_image
from src.processing.video_processor import process_video

CHECKPOINT = (
    Path("evaluation")
    / "real_world_annotation"
    / "results"
    / "experiment_06_rtdetrv2"
    / "model"
    / "model.safetensors"
)


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    model_dir = tmp_path / "rtdetr-model"
    model_dir.mkdir(exist_ok=True)
    defaults = {
        "project_root": tmp_path,
        "models_dir": tmp_path / "models",
        "outputs_dir": tmp_path / "outputs",
        "data_dir": tmp_path / "data",
        "detector_backend": "rtdetr",
        "rtdetr_model_dir": model_dir,
        "rtdetr_confidence_threshold": 0.5,
        "rtdetr_allowed_classes": ("person", "car"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_frame(height: int = 60, width: int = 80) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class FakeProcessor:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls: list[dict[str, object]] = []

    def __call__(self, *, images: object, return_tensors: str = "pt") -> dict[str, object]:
        self.calls.append({"images": images, "return_tensors": return_tensors})
        return {"pixel_values": images}

    def post_process_object_detection(
        self, outputs: object, *, target_sizes: object, threshold: float
    ) -> list[dict[str, object]]:
        return [self.payload]


class FakeModel:
    def __init__(self, id2label: dict[int, str]) -> None:
        self.config = SimpleNamespace(id2label=id2label)

    def __call__(self, **kwargs: object) -> object:
        return {}


def make_loaded_model(payload: dict[str, object]) -> RTDetrLoadedModel:
    return RTDetrLoadedModel(
        processor=FakeProcessor(payload),
        model=FakeModel({0: "person", 2: "car", 3: "truck"}),
    )


def test_missing_model_directory_raises_configuration_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing-model"
    settings = make_settings(tmp_path, rtdetr_model_dir=missing)
    with pytest.raises(ConfigurationError, match="not found"):
        RTDetrDetector(settings)


def test_missing_checkpoint_raises_model_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model({}))
    with pytest.raises(ModelError, match="checkpoint not found"):
        detector.load()


def test_checkpoint_sha_mismatch_raises_model_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"wrong")
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model({}))
    with pytest.raises(ModelError, match="SHA-256 mismatch"):
        detector.load()


def test_model_factory_failure_is_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)

    def failing_factory(path: Path) -> RTDetrLoadedModel:
        raise RuntimeError("factory failed")

    detector = RTDetrDetector(settings, model_factory=failing_factory)
    with pytest.raises(ModelError, match="factory failed"):
        detector.load()


def test_detect_filters_classes_confidence_and_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path, rtdetr_confidence_threshold=0.5)
    payload = {
        "scores": torch.tensor([0.9, 0.4, 0.8, 0.95]),
        "labels": torch.tensor([0, 0, 2, 3]),
        "boxes": torch.tensor(
            [
                [-1.0, 2.0, 10.0, 20.0],
                [1.0, 2.0, 5.0, 6.0],
                [20.0, 20.0, 30.0, 30.0],
                [40.0, 40.0, 41.0, 41.0],
            ]
        ),
    }
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model(payload))

    result = detector.detect(make_frame())

    assert result.model_name == "rtdetr-v2-r18vd"
    assert result.total_detections == 2
    assert [d.label for d in result.detections] == ["person", "car"]
    assert all(d.confidence >= 0.5 for d in result.detections)
    assert result.detections[0].x1 == 0.0
    assert result.detections[1].x2 == 30.0


def test_detect_skips_zero_area_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    payload = {
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[1.0, 2.0, 1.0, 10.0]]),
    }
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model(payload))

    result = detector.detect(make_frame())

    assert result.total_detections == 0
    assert result.status.value == "no_detections"


def test_confidence_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path, rtdetr_confidence_threshold=0.8)
    payload = {
        "scores": torch.tensor([0.9, 0.7]),
        "labels": torch.tensor([0, 0]),
        "boxes": torch.tensor([[1.0, 1.0, 10.0, 10.0], [11.0, 11.0, 20.0, 20.0]]),
    }
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model(payload))

    result = detector.detect(make_frame(), confidence=0.5)

    assert result.total_detections == 2


def test_invalid_confidence_raises_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model({}))
    with pytest.raises(ValidationError):
        detector.detect(make_frame(), confidence=1.5)


def test_inference_failure_is_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)

    class BrokenProcessor(FakeProcessor):
        def __call__(self, *, images: object, return_tensors: str = "pt") -> dict[str, object]:
            raise RuntimeError("processor failed")

    loaded = RTDetrLoadedModel(
        processor=BrokenProcessor({}),
        model=FakeModel({0: "person"}),
    )
    detector = RTDetrDetector(settings, model_factory=lambda path: loaded)
    with pytest.raises(ProcessingError, match="processor failed"):
        detector.detect(make_frame())


@pytest.mark.skipif(
    not CHECKPOINT.is_file(),
    reason="RT-DETRv2 checkpoint is not available",
)
def test_real_rtdetr_checkpoint_smoke(tmp_path: Path) -> None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        pytest.skip("transformers is not installed")
    settings = make_settings(
        tmp_path,
        rtdetr_model_dir=CHECKPOINT.parent,
        rtdetr_allowed_classes=("person", "car"),
    )
    detector = RTDetrDetector(settings)
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    result = detector.detect(frame)
    assert result.device == "cpu"
    assert result.model_name == "rtdetr-v2-r18vd"
    assert result.image_width == 120
    assert result.image_height == 100


def test_detector_selection_defaults_to_rf_detr(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, detector_backend="rf_detr")
    detector = get_detector(settings)
    assert type(detector).__name__ == "Detector"


def test_detector_selection_uses_rtdetr_when_configured(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, detector_backend="rtdetr")
    detector = get_detector(settings)
    assert isinstance(detector, RTDetrDetector)


def test_load_settings_defaults_to_rf_detr() -> None:
    from config.settings import load_settings

    settings = load_settings()
    assert settings.detector_backend == "rf_detr"


def test_rtdetr_image_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    payload = {
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[1.0, 2.0, 10.0, 20.0]]),
    }
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model(payload))
    image_path = tmp_path / "input.png"
    cv2.imwrite(str(image_path), np.zeros((40, 50, 3), dtype=np.uint8))

    result = process_image(image_path, settings=settings, detector=detector)

    assert result.total_detections == 1
    assert result.annotated_image_path is not None
    assert Path(result.annotated_image_path).is_file()


def test_rtdetr_video_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    (settings.rtdetr_model_dir / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(RTDetrDetector, "_verify_checkpoint", lambda self: None)
    payload = {
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[1.0, 2.0, 10.0, 20.0]]),
    }
    detector = RTDetrDetector(settings, model_factory=lambda path: make_loaded_model(payload))

    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"not-a-real-video")
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]
    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.get.side_effect = lambda prop: {
        cv2.CAP_PROP_FRAME_WIDTH: 64,
        cv2.CAP_PROP_FRAME_HEIGHT: 48,
        cv2.CAP_PROP_FPS: 25.0,
        cv2.CAP_PROP_FRAME_COUNT: 2,
    }.get(prop, 0)
    capture.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
    writer = MagicMock()
    writer.isOpened.return_value = True
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args, **kwargs: writer)
    monkeypatch.setattr(cv2, "VideoWriter_fourcc", lambda *args: 0)

    result = process_video(video_file, settings, detector=detector)

    assert result.frames_processed == 2
    assert result.total_detections == 2
