"""Tests for the RF-DETR detector using a fake model (no weights, no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config.settings import Settings
from src.detection.detector import (
    DOWNLOAD_HINT,
    Detection,
    DetectionResult,
    Detector,
    ProcessingStatus,
)
from src.exceptions import ConfigurationError, ModelError, ProcessingError, ValidationError


class FakeDetections:
    """Minimal stand-in for RF-DETR ``supervision.Detections`` output."""

    def __init__(
        self,
        xyxy: Any,
        confidence: Any,
        class_id: Any,
        names: Any = None,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        self.confidence = np.asarray(confidence, dtype=float).reshape(-1)
        self.class_id = np.asarray(class_id, dtype=float).reshape(-1)
        self.data = {
            "class_name": (names if names is not None else {0: "person", 2: "car", 5: "bus"})
        }
        self.metadata: dict[str, Any] = {}


class FakeModel:
    """Fake RF-DETR model that records ``predict`` calls and returns fixed output."""

    def __init__(self, results: Any = None, error: Exception | None = None):
        self.results = [] if results is None else results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.results


class FactorySpy:
    """Model factory that counts calls and can raise an error."""

    def __init__(self, model: Any = None, error: Exception | None = None) -> None:
        self.model = model
        self.error = error
        self.calls: list[Path] = []

    def __call__(self, model_path: Path) -> Any:
        self.calls.append(model_path)
        if self.error is not None:
            raise self.error
        return self.model


def make_settings(tmp_path: Path, *, weights: bool = True, **overrides: Any) -> Settings:
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    if weights:
        (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    defaults: dict[str, Any] = {
        "project_root": tmp_path,
        "models_dir": models_dir,
        "outputs_dir": tmp_path / "outputs",
        "data_dir": tmp_path / "data",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_frame(height: int = 80, width: int = 120) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def write_png(path: Path, frame: np.ndarray) -> Path:
    success, encoded = cv2.imencode(".png", frame)
    assert success
    path.write_bytes(encoded.tobytes())
    return path


def single_result(
    boxes: list[tuple[float, float, float, float]],
    confidences: list[float],
    classes: list[int],
    names: Any = None,
) -> FakeDetections:
    return FakeDetections(
        xyxy=boxes,
        confidence=confidences,
        class_id=classes,
        names=names,
    )


# --- Initialization and lazy loading -------------------------------------------------


def test_init_is_lazy_and_uses_cpu_by_default(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    factory = FactorySpy(FakeModel())

    detector = Detector(settings, model_factory=factory)

    assert settings.device == "cpu"
    assert settings.model_name == "rf-detr-nano.pth"
    assert detector.settings.device == "cpu"
    assert detector.is_loaded is False
    assert factory.calls == []


def test_load_uses_configured_checkpoint_path_and_caches(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    model = FakeModel()
    factory = FactorySpy(model)
    detector = Detector(settings, model_factory=factory)

    first = detector.load()
    second = detector.load()

    assert first is model
    assert second is model
    assert detector.is_loaded is True
    assert factory.calls == [settings.model_path]


def test_detect_loads_model_only_once_across_images(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    model = FakeModel([single_result([], [], [])])
    factory = FactorySpy(model)
    detector = Detector(settings, model_factory=factory)

    detector.detect(make_frame())
    detector.detect(make_frame())

    assert len(factory.calls) == 1
    assert len(model.calls) == 2


def test_unload_releases_model(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    factory = FactorySpy(FakeModel())
    detector = Detector(settings, model_factory=factory)

    detector.load()
    detector.unload()

    assert detector.is_loaded is False
    detector.load()
    assert len(factory.calls) == 2


def test_detector_passes_threshold_and_rgb_frame_to_rfdetr(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, device="cpu")
    model = FakeModel([single_result([], [], [])])
    detector = Detector(settings, model_factory=FactorySpy(model))
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 30)  # BGR

    detector.detect(frame)

    call = model.calls[0]
    assert call["threshold"] == settings.confidence_threshold
    assert call["include_source_image"] is False
    assert call["images"].shape == (4, 4, 3)
    assert tuple(int(v) for v in call["images"][0, 0]) == (30, 20, 10)


def test_invalid_device_raises_configuration_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, device="tpu")
    with pytest.raises(ConfigurationError):
        Detector(settings, model_factory=FactorySpy(FakeModel()))


def test_unavailable_cuda_device_raises_configuration_error(tmp_path: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this machine")
    settings = make_settings(tmp_path, device="cuda")
    with pytest.raises(ConfigurationError, match="CUDA"):
        Detector(settings, model_factory=FactorySpy(FakeModel()))


def test_model_path_without_extension_raises_configuration_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    bad = Settings(
        project_root=tmp_path,
        models_dir=tmp_path / "models",
        model_path_override=tmp_path / "weights_without_suffix",
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )
    assert settings.model_path.suffix == ".pth"
    with pytest.raises(ConfigurationError):
        Detector(bad, model_factory=FactorySpy(FakeModel()))


# --- Model loading and inference errors ----------------------------------------------


def test_missing_weights_raise_model_error_without_download(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, weights=False)
    factory = FactorySpy(FakeModel())
    detector = Detector(settings, model_factory=factory)

    with pytest.raises(ModelError) as excinfo:
        detector.detect(make_frame())

    message = str(excinfo.value)
    assert "not found" in message
    assert "rf-detr-nano.pth" in message
    assert "scripts/download_model.py" in message
    assert DOWNLOAD_HINT in message
    assert factory.calls == []
    assert detector.is_loaded is False


def test_load_failure_is_wrapped_in_model_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    factory = FactorySpy(error=RuntimeError("broken checkpoint"))
    detector = Detector(settings, model_factory=factory)

    with pytest.raises(ModelError, match="broken checkpoint"):
        detector.load()
    assert detector.is_loaded is False


def test_model_factory_returning_none_raises_model_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detector = Detector(settings, model_factory=FactorySpy(model=None))
    with pytest.raises(ModelError):
        detector.load()


def test_inference_failure_is_wrapped_in_processing_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    model = FakeModel(error=RuntimeError("inference crashed"))
    detector = Detector(settings, model_factory=FactorySpy(model))

    with pytest.raises(ProcessingError, match="inference crashed"):
        detector.detect(make_frame())


# --- Input validation ----------------------------------------------------------------


def test_detect_rejects_invalid_frames(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    model = FakeModel()
    detector = Detector(settings, model_factory=FactorySpy(model))

    with pytest.raises(ValidationError):
        detector.detect("not-an-array")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        detector.detect(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValidationError):
        detector.detect(np.zeros((0, 10, 3), dtype=np.uint8))
    assert model.calls == []


def test_invalid_confidence_override_raises_validation_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detector = Detector(settings, model_factory=FactorySpy(FakeModel()))

    with pytest.raises(ValidationError):
        detector.detect(make_frame(), confidence=1.5)
    with pytest.raises(ValidationError):
        detector.detect(make_frame(), confidence=-0.1)


def test_detect_accepts_image_path(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    source = write_png(tmp_path / "frame.png", make_frame(60, 90))
    model = FakeModel([single_result([], [], [])])
    detector = Detector(settings, model_factory=FactorySpy(model))

    result = detector.detect(source)

    assert result.image_path == source.resolve()
    assert result.image_width == 90
    assert result.image_height == 60
    assert model.calls[0]["images"].shape == (60, 90, 3)


def test_detect_rejects_missing_image_path(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    detector = Detector(settings, model_factory=FactorySpy(FakeModel()))
    with pytest.raises(ValidationError):
        detector.detect(tmp_path / "missing.png")


# --- Result extraction ---------------------------------------------------------------


def test_empty_results_return_empty_detection_result(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    for results in ([], [None], [FakeDetections([], [], [])]):
        detector = Detector(settings, model_factory=FactorySpy(FakeModel(results)))
        result = detector.detect(make_frame(50, 70))

        assert isinstance(result, DetectionResult)
        assert result.total_detections == 0
        assert result.detections == ()
        assert result.status is ProcessingStatus.NO_DETECTIONS
        assert result.image_width == 70
        assert result.image_height == 50
        assert result.inference_ms >= 0.0
        assert result.model_name == "rf-detr-nano.pth"
        assert result.device == "cpu"
        assert result.annotated_image_path is None
        assert result.image_path is None


def test_multiple_detections_are_extracted_with_fields(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    result_obj = single_result(
        boxes=[(10.5, 20.0, 30.0, 40.0), (5.0, 5.0, 25.0, 35.0), (0.0, 0.0, 15.0, 15.0)],
        confidences=[0.7, 0.9, 0.4],
        classes=[0, 2, 99],  # class 99 is not in names and falls back to the id
    )
    model = FakeModel([result_obj])
    detector = Detector(settings, model_factory=FactorySpy(model))

    result = detector.detect(make_frame())

    assert result.status is ProcessingStatus.SUCCESS
    assert result.total_detections == 3
    # Sorted by confidence, highest first.
    labels = [d.label for d in result.detections]
    assert labels == ["car", "person", "99"]
    first = result.detections[1]
    assert isinstance(first, Detection)
    assert first.class_id == 0
    assert first.confidence == pytest.approx(0.7)
    assert first.box == (10.5, 20.0, 30.0, 40.0)
    assert (first.x1, first.y1, first.x2, first.y2) == (10.5, 20.0, 30.0, 40.0)


def test_detections_below_threshold_are_filtered(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, confidence_threshold=0.5)
    result_obj = single_result(
        boxes=[(1, 1, 10, 10), (2, 2, 20, 20), (3, 3, 30, 30)],
        confidences=[0.49, 0.5, 0.95],
        classes=[0, 2, 0],
    )
    model = FakeModel([result_obj])
    detector = Detector(settings, model_factory=FactorySpy(model))

    result = detector.detect(make_frame())

    assert [d.confidence for d in result.detections] == pytest.approx([0.95, 0.5])
    assert model.calls[0]["threshold"] == 0.5

    # A stricter per-call override filters further.
    override = detector.detect(make_frame(), confidence=0.9)
    assert [d.confidence for d in override.detections] == pytest.approx([0.95])
    assert model.calls[1]["threshold"] == 0.9

    none_left = detector.detect(make_frame(), confidence=0.99)
    assert none_left.total_detections == 0
    assert none_left.status is ProcessingStatus.NO_DETECTIONS


def test_list_class_names_are_supported(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    result_obj = single_result(
        boxes=[(0, 0, 10, 10)],
        confidences=[0.8],
        classes=[1],
        names=["background", "bicycle"],
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([result_obj])))

    result = detector.detect(make_frame())

    assert result.detections[0].label == "bicycle"


def test_torch_tensor_outputs_are_supported(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    settings = make_settings(tmp_path)
    result_obj = FakeDetections(
        xyxy=torch.tensor([[1.0, 2.0, 11.0, 12.0]]),
        confidence=torch.tensor([0.85]),
        class_id=torch.tensor([2.0]),
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([result_obj])))

    result = detector.detect(make_frame())

    assert result.total_detections == 1
    detection = result.detections[0]
    assert detection.label == "car"
    assert detection.class_id == 2
    assert detection.confidence == pytest.approx(0.85)
    assert detection.box == (1.0, 2.0, 11.0, 12.0)


def test_result_to_dict_is_json_friendly(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    result_obj = single_result([(1, 2, 3, 4)], [0.6], [0])
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([result_obj])))
    source = write_png(tmp_path / "sample.png", make_frame())

    data = detector.detect(source).to_dict()

    assert data["image_path"] == str(source.resolve())
    assert data["status"] == "success"
    assert data["total_detections"] == 1
    assert data["detections"][0]["label"] == "person"
    assert data["detections"][0]["x1"] == 1.0


def test_default_model_factory_not_called_during_init(tmp_path: Path) -> None:
    # Creating a Detector with the real factory must not import RF-DETR yet.
    settings = make_settings(tmp_path, weights=False)
    detector = Detector(settings)
    assert detector.is_loaded is False
    with pytest.raises(ModelError):
        detector.detect(make_frame())


def test_out_of_bounds_boxes_are_clipped_and_degenerate_boxes_dropped(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    result_obj = single_result(
        boxes=[(-5.0, -10.0, 130.0, 90.0), (10.0, 10.0, 10.0, 20.0), (5.0, 5.0, 15.0, 25.0)],
        confidences=[0.9, 0.85, 0.8],
        classes=[0, 0, 2],
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([result_obj])))

    result = detector.detect(make_frame(80, 120))

    assert result.total_detections == 2
    clipped = result.detections[0]
    assert clipped.box == (0.0, 0.0, 120.0, 80.0)
    assert result.detections[1].box == (5.0, 5.0, 15.0, 25.0)


def test_result_model_name_uses_configured_model_path(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "custom.pth").write_bytes(b"fake-weights")
    settings = Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        model_path_override=models_dir / "custom.pth",
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )
    detector = Detector(settings, model_factory=FactorySpy(FakeModel([single_result([], [], [])])))

    result = detector.detect(make_frame())

    assert result.model_name == "custom.pth"
