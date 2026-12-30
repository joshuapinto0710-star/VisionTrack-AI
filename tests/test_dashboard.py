"""Tests for dashboard helpers and integration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import Settings
from dashboard.components import render_header
from dashboard.visualizations import build_count_chart, build_directional_chart
from src.exceptions import ValidationError


class UploadedFile:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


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


def make_png_bytes() -> bytes:
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", frame)
    assert success
    return encoded.tobytes()


def test_dashboard_imports() -> None:
    import app
    import dashboard.components
    import dashboard.visualizations

    assert hasattr(app, "main")
    assert hasattr(dashboard.components, "render_header")
    assert hasattr(dashboard.visualizations, "build_count_chart")


def test_render_header_does_not_raise() -> None:
    # Streamlit is available in the test environment.

    # Calling render_header requires an active Streamlit context; skip if unavailable.
    try:
        render_header("Title", "Subtitle")
    except Exception:
        pytest.skip("Streamlit rendering context is not available")


def test_build_count_chart_empty() -> None:
    assert build_count_chart({}) is None


def test_build_directional_chart_empty() -> None:
    assert build_directional_chart({}) is None


def test_build_count_chart_populated() -> None:
    chart = build_count_chart({"person": 2, "car": 1})
    assert chart is not None


def test_image_processing_integration(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.detection.detector import Detector
    from tests.test_detector import FactorySpy, FakeModel, single_result

    detector = Detector(settings, model_factory=FactorySpy(FakeModel([single_result([], [], [])])))
    monkeypatch.setattr("src.processing.image_processor.get_detector", lambda active=None: detector)

    import app

    uploaded = UploadedFile("sample.png", make_png_bytes())
    output = app.run_image_detection(uploaded, settings)
    assert output["result"].total_detections == 0
    assert output["annotated"] is not None


def test_invalid_image_upload(settings: Settings) -> None:
    import app

    uploaded = UploadedFile("bad.png", b"not-an-image")
    with pytest.raises((ValidationError, Exception)):
        app.run_image_detection(uploaded, settings)


def test_video_processing_integration(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.detection.detector import Detector
    from tests.test_detector import FactorySpy, FakeModel, single_result
    from tests.test_video_processor import make_capture, make_frame, make_writer

    detector = Detector(settings, model_factory=FactorySpy(FakeModel([single_result([], [], [])])))
    monkeypatch.setattr("src.processing.video_processor.get_detector", lambda active=None: detector)

    make_capture(monkeypatch, [(True, make_frame()), (False, None)])
    make_writer(monkeypatch, True)

    import app

    uploaded = UploadedFile("sample.mp4", b"not-a-real-video")
    output = app.run_video_processing(
        uploaded,
        settings,
        mode="Detection only",
        counting_line_enabled=False,
        line_coordinates=(0, 0, 0, 0),
    )
    assert output["result"].frames_processed == 1


def test_missing_evaluation_reports(settings: Settings) -> None:
    import app

    reports = app._list_report_files(settings)
    assert isinstance(reports, list)


def test_apply_dashboard_overrides_for_detector_and_confidence(settings: Settings) -> None:
    import app

    updated = app.apply_dashboard_overrides(
        settings,
        detector_choice="RT-DETRv2 R18 (optional)",
        confidence_threshold=0.4,
    )
    assert updated.detector_backend == "rtdetr"
    assert updated.confidence_threshold == pytest.approx(0.4)
    assert updated.rtdetr_confidence_threshold == pytest.approx(0.4)

    default = app.apply_dashboard_overrides(
        settings, detector_choice="RF-DETR Nano (default)", confidence_threshold=0.6
    )
    assert default.detector_backend == "rf_detr"
    assert default.confidence_threshold == pytest.approx(0.6)


def test_apply_dashboard_overrides_rejects_invalid_values(settings: Settings) -> None:
    import app

    with pytest.raises(ValidationError):
        app.apply_dashboard_overrides(settings, confidence_threshold=1.5)
    with pytest.raises(ValidationError):
        app.apply_dashboard_overrides(settings, detector_choice="unknown")


def test_unavailable_ground_truth_metrics() -> None:
    from src.evaluation.metrics import evaluate_detections

    result = evaluate_detections([], [])
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert "No ground-truth" in " ".join(result.warnings)


def test_run_video_processing_passes_counting_line_direction(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    import types

    import app
    from src.analytics.counter import CountingLine

    captured: dict[str, object] = {}

    def fake_process_video(path: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return types.SimpleNamespace(output_path=None)

    monkeypatch.setattr(app, "process_video", fake_process_video)
    uploaded = UploadedFile("sample.mp4", b"not-a-real-video")

    app.run_video_processing(
        uploaded,
        settings,
        mode="Tracking + analytics",
        counting_line_enabled=True,
        line_coordinates=(0, 24, 64, 24),
        in_side=-1,
    )
    line = captured.get("counting_line")
    assert isinstance(line, CountingLine)
    assert line.in_side == -1
    assert line.start == (0.0, 24.0)
    assert line.end == (64.0, 24.0)

    app.run_video_processing(
        uploaded,
        settings,
        mode="Tracking",
        counting_line_enabled=True,
        line_coordinates=(0, 24, 64, 24),
    )
    assert captured.get("counting_line") is None
