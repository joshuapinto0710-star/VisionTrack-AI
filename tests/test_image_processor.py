"""Tests for the image detection workflow: annotate, save, process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config.settings import Settings
from src.detection.detector import Detection, Detector, ProcessingStatus
from src.exceptions import (
    ConfigurationError,
    FileHandlingError,
    ModelError,
    ValidationError,
)
from src.processing import image_processor as image_processor_module
from src.processing.image_processor import (
    annotate_image,
    get_detector,
    process_image,
    save_image,
    validate_image_file,
)
from tests.test_detector import FactorySpy, FakeDetections, FakeModel, single_result


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "rf-detr-nano.pth").write_bytes(b"fake-weights")
    return Settings(
        project_root=tmp_path,
        models_dir=models_dir,
        outputs_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
    )


def write_png(path: Path, image: np.ndarray) -> Path:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def black_image(height: int = 100, width: int = 140) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def make_detector(
    settings: Settings,
    results: list[Any] | None = None,
) -> tuple[Detector, FakeModel, FactorySpy]:
    model = FakeModel(results)
    factory = FactorySpy(model)
    return Detector(settings, model_factory=factory), model, factory


def sample_detection(**overrides: Any) -> Detection:
    values: dict[str, Any] = {
        "class_id": 0,
        "label": "person",
        "confidence": 0.9,
        "x1": 10.0,
        "y1": 15.0,
        "x2": 60.0,
        "y2": 85.0,
    }
    values.update(overrides)
    return Detection(**values)


# --- Annotating and saving -----------------------------------------------------------


def test_annotate_image_draws_boxes_and_labels() -> None:
    original = black_image()
    annotated = annotate_image(original, [sample_detection()])

    assert annotated.shape == original.shape
    assert np.all(original == 0), "input image must not be modified"
    assert np.any(annotated != original), "annotation must draw on the image"
    # Box border pixels should be coloured.
    assert annotated[15, 35].any()
    assert annotated[85, 35].any()


def test_annotate_image_without_detections_returns_unchanged_copy() -> None:
    original = black_image()
    annotated = annotate_image(original, [])

    assert annotated is not original
    assert np.array_equal(annotated, original)


def test_annotate_image_handles_box_near_top_edge() -> None:
    original = black_image()
    detection = sample_detection(x1=0.0, y1=0.0, x2=40.0, y2=40.0)
    annotated = annotate_image(original, [detection])
    assert annotated.shape == original.shape
    assert np.any(annotated != 0)


def test_annotate_image_clamps_box_outside_image() -> None:
    original = black_image(50, 60)
    detection = sample_detection(x1=-20.0, y1=-10.0, x2=200.0, y2=300.0)
    annotated = annotate_image(original, [detection])
    assert annotated.shape == original.shape


def test_save_image_writes_readable_file(tmp_path: Path) -> None:
    frame = np.full((30, 40, 3), 99, dtype=np.uint8)
    output = tmp_path / "out.png"

    saved = save_image(frame, output)

    assert saved == output
    assert output.is_file()
    decoded = cv2.imdecode(np.frombuffer(output.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (30, 40, 3)


def test_save_image_rejects_missing_extension(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        save_image(black_image(), tmp_path / "no_extension")


def test_save_image_wraps_write_errors(tmp_path: Path) -> None:
    existing_dir = tmp_path / "folder"
    existing_dir.mkdir()
    with pytest.raises(FileHandlingError):
        save_image(black_image(), existing_dir)


def test_save_image_rejects_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        save_image(black_image(), tmp_path / "out.txt")


# --- Full image workflow -------------------------------------------------------------


def test_process_image_saves_annotated_image_and_returns_result(
    tmp_path: Path, settings: Settings
) -> None:
    source = write_png(tmp_path / "street.png", black_image(100, 140))
    results = [single_result([(10.0, 15.0, 60.0, 85.0)], [0.9], [0])]
    detector, model, factory = make_detector(settings, results)

    result = process_image(source, settings, detector=detector)

    assert result.image_path == source.resolve()
    assert result.image_width == 140
    assert result.image_height == 100
    assert result.total_detections == 1
    assert result.status is ProcessingStatus.SUCCESS
    assert result.inference_ms >= 0.0
    assert result.model_name == "rf-detr-nano.pth"
    assert result.device == "cpu"

    detection = result.detections[0]
    assert detection.label == "person"
    assert detection.box == (10.0, 15.0, 60.0, 85.0)
    assert detection.confidence == pytest.approx(0.9)

    annotated_path = result.annotated_image_path
    assert annotated_path == settings.image_output_dir / "street_annotated.jpg"
    assert annotated_path.is_file()
    saved = cv2.imdecode(
        np.frombuffer(annotated_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    assert saved is not None
    assert saved.shape == (100, 140, 3)
    assert saved.any(), "annotated image should contain drawn boxes"

    assert len(factory.calls) == 1
    assert len(model.calls) == 1
    assert model.calls[0]["threshold"] == settings.confidence_threshold
    assert model.calls[0]["images"].shape == (100, 140, 3)


def test_process_image_with_no_detections_still_saves_output(
    tmp_path: Path, settings: Settings
) -> None:
    source = write_png(tmp_path / "empty.png", black_image(40, 50))
    detector, _, _ = make_detector(settings, [single_result([], [], [])])

    result = process_image(source, settings, detector=detector)

    assert result.total_detections == 0
    assert result.detections == ()
    assert result.status is ProcessingStatus.NO_DETECTIONS
    assert result.annotated_image_path is not None
    assert result.annotated_image_path.is_file()


def test_process_image_handles_no_results_object(tmp_path: Path, settings: Settings) -> None:
    source = write_png(tmp_path / "plain.png", black_image(40, 50))
    detector, _, _ = make_detector(settings, [None])

    result = process_image(source, settings, detector=detector)

    assert result.total_detections == 0
    assert result.status is ProcessingStatus.NO_DETECTIONS


def test_process_image_reuses_loaded_model_across_calls(tmp_path: Path, settings: Settings) -> None:
    first = write_png(tmp_path / "one.png", black_image())
    second = write_png(tmp_path / "two.png", black_image())
    detector, model, factory = make_detector(settings, [single_result([], [], [])])

    result_one = process_image(first, settings, detector=detector)
    result_two = process_image(second, settings, detector=detector)

    assert result_one.annotated_image_path != result_two.annotated_image_path
    assert result_one.annotated_image_path.name == "one_annotated.jpg"
    assert result_two.annotated_image_path.name == "two_annotated.jpg"
    assert len(factory.calls) == 1
    assert len(model.calls) == 2


def test_process_image_uses_shared_default_detector(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector, _, factory = make_detector(settings, [single_result([], [], [])])
    calls: list[Settings] = []

    def fake_get_detector(active: Settings) -> Detector:
        calls.append(active)
        return detector

    monkeypatch.setattr(image_processor_module, "get_detector", fake_get_detector)
    source = write_png(tmp_path / "a.png", black_image())

    process_image(source, settings)
    process_image(source, settings)

    assert len(calls) == 2
    assert calls[0] is settings
    assert len(factory.calls) == 1


def test_get_detector_is_cached_per_settings(settings: Settings) -> None:
    image_processor_module._create_detector.cache_clear()
    try:
        first = get_detector(settings)
        second = get_detector(settings)
        assert first is second
        assert first.is_loaded is False
    finally:
        image_processor_module._create_detector.cache_clear()


def test_process_image_rejects_mismatched_detector_settings(
    tmp_path: Path, settings: Settings
) -> None:
    other_settings = Settings(
        project_root=settings.project_root,
        models_dir=settings.models_dir,
        outputs_dir=settings.outputs_dir / "other",
        data_dir=settings.data_dir,
    )
    detector, _, _ = make_detector(other_settings, [single_result([], [], [])])
    source = write_png(tmp_path / "frame.png", black_image())

    with pytest.raises(ConfigurationError):
        process_image(source, settings, detector=detector)


def test_process_image_custom_and_unsafe_output_filename(
    tmp_path: Path, settings: Settings
) -> None:
    source = write_png(tmp_path / "frame.png", black_image())
    detector, _, _ = make_detector(settings, [single_result([], [], [])])

    result = process_image(source, settings, detector=detector, output_filename="custom.jpg")
    assert result.annotated_image_path == settings.image_output_dir / "custom.jpg"
    assert result.annotated_image_path.is_file()

    with pytest.raises(ValidationError):
        process_image(source, settings, detector=detector, output_filename="../escape.jpg")


def test_process_image_creates_output_directory(tmp_path: Path, settings: Settings) -> None:
    assert not settings.image_output_dir.exists()
    source = write_png(tmp_path / "frame.png", black_image())
    detector, _, _ = make_detector(settings, [single_result([], [], [])])

    process_image(source, settings, detector=detector)

    assert settings.image_output_dir.is_dir()


def test_process_image_rejects_corrupted_image(tmp_path: Path, settings: Settings) -> None:
    source = tmp_path / "broken.jpg"
    source.write_bytes(b"not-a-jpeg")
    detector, model, _ = make_detector(settings, [])

    with pytest.raises(ValidationError):
        process_image(source, settings, detector=detector)
    assert model.calls == []


def test_process_image_rejects_missing_and_unsupported_input(
    tmp_path: Path, settings: Settings
) -> None:
    detector, model, _ = make_detector(settings, [])
    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")

    with pytest.raises(ValidationError):
        process_image(tmp_path / "missing.png", settings, detector=detector)
    with pytest.raises(ValidationError):
        process_image(text, settings, detector=detector)
    assert model.calls == []


def test_process_image_reports_missing_weights_without_download(
    tmp_path: Path, settings: Settings
) -> None:
    settings_without_weights = Settings(
        project_root=settings.project_root,
        models_dir=tmp_path / "empty_models",
        outputs_dir=settings.outputs_dir,
        data_dir=settings.data_dir,
    )
    source = write_png(tmp_path / "frame.png", black_image())
    detector = Detector(settings_without_weights)

    with pytest.raises(ModelError, match="scripts/download_model.py"):
        process_image(source, settings_without_weights, detector=detector)


def test_validate_image_file_remains_available(tmp_path: Path, settings: Settings) -> None:
    source = write_png(tmp_path / "ok.png", black_image(10, 10))
    assert validate_image_file(source, settings) == source.resolve()
    with pytest.raises(ValidationError):
        validate_image_file(tmp_path / "missing.png", settings)


def test_annotate_supports_boxes_out_of_order() -> None:
    original = black_image()
    detection = sample_detection(class_id=2, label="car", x1=90.0, y1=70.0, x2=20.0, y2=10.0)
    annotated = annotate_image(original, [detection])
    assert annotated[10, 20].any() or annotated[70, 90].any()


def test_fake_detections_helper_is_used() -> None:
    detections = FakeDetections(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)))
    assert detections.xyxy.shape == (0, 4)
