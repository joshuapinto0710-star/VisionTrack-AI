"""RF-DETR-based object detection engine.

The detector loads a local RF-DETR Nano checkpoint on first use. It never
downloads weights automatically. Run ``python scripts/download_model.py`` to
download the configured model explicitly.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import Settings, load_settings
from src.detection.preprocessing import load_image, validate_frame
from src.exceptions import ConfigurationError, ModelError, ProcessingError, ValidationError
from src.logging_utils import get_logger

logger = get_logger("detection.detector")

DOWNLOAD_HINT = (
    "VisionTrack AI does not download weights automatically.\n"
    "Download the configured RF-DETR Nano checkpoint explicitly with:\n"
    "    python scripts/download_model.py\n"
    "or place the checkpoint file at the path shown above."
)


class ProcessingStatus(StrEnum):
    """Outcome of one detection request."""

    SUCCESS = "success"
    NO_DETECTIONS = "no_detections"


@dataclass(frozen=True)
class Detection:
    """One detected object with pixel coordinates in ``(x1, y1, x2, y2)`` form."""

    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        """Bounding box as ``(x1, y1, x2, y2)``."""
        return (self.x1, self.y1, self.x2, self.y2)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": self.confidence,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }


@dataclass(frozen=True)
class DetectionResult:
    """Structured result of detecting objects in one image."""

    image_path: Path | None
    image_width: int
    image_height: int
    detections: tuple[Detection, ...]
    inference_ms: float
    model_name: str
    device: str
    status: ProcessingStatus
    annotated_image_path: Path | None = None

    @property
    def total_detections(self) -> int:
        """Number of detections in this result."""
        return len(self.detections)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "image_path": str(self.image_path) if self.image_path is not None else None,
            "annotated_image_path": (
                str(self.annotated_image_path) if self.annotated_image_path is not None else None
            ),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "total_detections": self.total_detections,
            "inference_ms": self.inference_ms,
            "model_name": self.model_name,
            "device": self.device,
            "status": self.status.value,
            "detections": [detection.to_dict() for detection in self.detections],
        }


def _default_model_factory(model_path: Path, device: str = "cpu") -> Any:
    """Create an RF-DETR Nano model from an existing local checkpoint."""
    from rfdetr import RFDETRNano

    return RFDETRNano(pretrain_weights=str(model_path), device=device)


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a tensor, array, or sequence to a numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _resolve_label(names: Any, class_id: int, index: int = 0, count: int | None = None) -> str:
    """Return the class name for a detection from RF-DETR or COCO class data."""
    if names is None:
        return str(class_id)
    if isinstance(names, Mapping):
        name = names.get(class_id, names.get(str(class_id)))
        return str(name) if name is not None else str(class_id)
    if isinstance(names, np.ndarray):
        names = names.tolist()
    if isinstance(names, (list, tuple)):
        if count is not None and len(names) == count and 0 <= index < len(names):
            return str(names[index])
        if 0 <= class_id < len(names):
            return str(names[class_id])
        if 0 <= index < len(names):
            return str(names[index])
    return str(class_id)


def _labels_for_result(result: Any, count: int) -> Any:
    """Return class labels supplied by an RF-DETR ``Detections`` object."""
    data = getattr(result, "data", None)
    if isinstance(data, Mapping) and "class_name" in data:
        return data["class_name"]
    names = getattr(result, "names", None)
    if names is not None:
        return names
    try:
        from rfdetr.assets.coco_classes import COCO_CLASSES

        return COCO_CLASSES
    except Exception:
        return [str(index) for index in range(count)]


def _box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Return IoU for two boxes in ``(x1, y1, x2, y2)`` form."""
    ax1, ay1, ax2, ay2 = (float(value) for value in box_a)
    bx1, by1, bx2, by2 = (float(value) for value in box_b)
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


class Detector:
    """RF-DETR object detector with lazy model loading and cached inference.

    The checkpoint is checked and loaded on the first call to :meth:`load` or
    :meth:`detect`. Later calls reuse the loaded model. No weights are
    downloaded. Pass ``model_factory`` to inject a fake model in tests.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.settings.validate()
        self._validate_model_configuration()
        self._model_factory = model_factory or (
            lambda path: _default_model_factory(path, self.settings.device)
        )
        self._model: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True when the model is loaded in memory."""
        return self._model is not None

    def _validate_model_configuration(self) -> None:
        """Check the device and model path before loading anything."""
        if self.settings.model_path.suffix == "":
            raise ConfigurationError(
                f"model_path must include a file name with an extension, "
                f"got {self.settings.model_path}"
            )
        device = self.settings.device
        if device == "cpu":
            return
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - torch is a required dependency
            raise ConfigurationError(
                f"Device {device!r} requires PyTorch, which is not installed"
            ) from exc
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ConfigurationError(
                    f"Device {device!r} is not available: CUDA was not found. Use VT_DEVICE=cpu."
                )
            if ":" in device:
                index = int(device.split(":")[1])
                if index >= torch.cuda.device_count():
                    raise ConfigurationError(
                        f"Device {device!r} is out of range: only "
                        f"{torch.cuda.device_count()} CUDA device(s) found"
                    )
        elif device == "mps" and not torch.backends.mps.is_available():
            raise ConfigurationError(
                "Device 'mps' is not available on this machine. Use VT_DEVICE=cpu."
            )

    def load(self) -> Any:
        """Load and return the RF-DETR model. Later calls return the same model.

        Raises ModelError when the checkpoint is missing or cannot be loaded.
        """
        if self._model is not None:
            return self._model

        model_path = self.settings.model_path
        if not model_path.is_file():
            raise ModelError(f"Model weights not found: {model_path}\n{DOWNLOAD_HINT}")

        try:
            model = self._model_factory(model_path)
        except Exception as exc:
            raise ModelError(f"Failed to load model {model_path.name}: {exc}") from exc
        if model is None:
            raise ModelError(f"Model factory returned no model for {model_path.name}")

        self._model = model
        logger.info("Loaded model %s on device %s", model_path.name, self.settings.device)
        return model

    def unload(self) -> None:
        """Release the loaded model so later calls load it again."""
        if self._model is not None:
            self._model = None
            logger.info("Unloaded model %s", self.settings.model_name)

    def detect(
        self,
        image: np.ndarray | str | Path,
        *,
        confidence: float | None = None,
        source_path: Path | None = None,
    ) -> DetectionResult:
        """Run RF-DETR detection on one image and return structured results.

        ``image`` may be a BGR numpy frame or a path to an image file. The
        confidence threshold defaults to ``settings.confidence_threshold``.
        Pass ``source_path`` with a numpy frame when the frame was loaded from
        a file, so the result keeps the source path. Raises ValidationError for
        bad input, ModelError for loading problems, and ProcessingError when
        inference fails.
        """
        if confidence is not None and not 0.0 <= confidence <= 1.0:
            raise ValidationError(f"confidence must be between 0.0 and 1.0, got {confidence}")

        resolved_source: Path | None = None
        if isinstance(image, (str, Path)):
            resolved_source = Path(image).resolve()
            frame = load_image(image, self.settings)
        else:
            if source_path is not None:
                resolved_source = Path(source_path).resolve()
            frame = validate_frame(image)

        threshold = self.settings.confidence_threshold if confidence is None else confidence
        model = self.load()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        start = time.perf_counter()
        try:
            raw_results = model.predict(
                images=rgb_frame,
                threshold=threshold,
                include_source_image=False,
            )
        except Exception as exc:
            raise ProcessingError(f"Object detection failed: {exc}") from exc
        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

        height, width = frame.shape[:2]
        detections = self._extract_detections(raw_results, threshold, width, height)
        if not detections:
            target = getattr(self.settings, "target_classes", ())
            logger.warning(
                "RF-DETR returned 0 detections at confidence %.2f "
                "(target classes: %s). A different threshold or class list may be needed.",
                threshold,
                ", ".join(str(label) for label in target) or "all",
            )
        status = ProcessingStatus.SUCCESS if detections else ProcessingStatus.NO_DETECTIONS
        logger.debug(
            "Detected %d object(s) in %.2f ms on %s",
            len(detections),
            inference_ms,
            self.settings.device,
        )
        return DetectionResult(
            image_path=resolved_source,
            image_width=int(width),
            image_height=int(height),
            detections=detections,
            inference_ms=inference_ms,
            model_name=self.settings.model_path.name,
            device=self.settings.device,
            status=status,
        )

    def _extract_detections(
        self,
        raw_results: Any,
        threshold: float,
        width: int,
        height: int,
    ) -> tuple[Detection, ...]:
        """Convert RF-DETR detections into sorted, clipped Detection objects."""
        results = raw_results if isinstance(raw_results, (list, tuple)) else [raw_results]
        target_classes = {
            str(label).strip().lower()
            for label in getattr(self.settings, "target_classes", ())
            if str(label).strip()
        }
        detections: list[Detection] = []
        for result in results:
            if result is None:
                continue
            if not hasattr(result, "xyxy"):
                continue
            xyxy = _as_numpy(result.xyxy).reshape(-1, 4)
            confidences = _as_numpy(getattr(result, "confidence", [])).reshape(-1)
            classes = _as_numpy(getattr(result, "class_id", [])).reshape(-1)
            labels = _labels_for_result(result, len(xyxy))
            for index, (coords, score_value, class_value) in enumerate(
                zip(xyxy, confidences, classes, strict=False)
            ):
                score = float(score_value)
                if score < threshold:
                    continue
                class_id = int(class_value)
                raw_x1, raw_y1, raw_x2, raw_y2 = (float(value) for value in coords)
                # RF-DETR can return boxes slightly outside the frame. Clip them
                # to the image and drop degenerate boxes, as RT-DETRv2 does.
                x1 = min(max(raw_x1, 0.0), float(width))
                y1 = min(max(raw_y1, 0.0), float(height))
                x2 = min(max(raw_x2, 0.0), float(width))
                y2 = min(max(raw_y2, 0.0), float(height))
                if x2 <= x1 or y2 <= y1:
                    continue
                label = _resolve_label(labels, class_id, index, len(xyxy))
                if target_classes and str(label).strip().lower() not in target_classes:
                    continue
                detections.append(
                    Detection(
                        class_id=class_id,
                        label=label,
                        confidence=score,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )
        detections.sort(key=lambda item: item.confidence, reverse=True)
        # RF-DETR can return overlapping duplicate boxes. Class-aware NMS at
        # IoU 0.70 removes redundant duplicates without suppressing genuine
        # neighbouring objects; this matches the measured Phase 3 result.
        kept: list[Detection] = []
        for detection in detections:
            if any(
                existing.class_id == detection.class_id
                and _box_iou(existing.box, detection.box) >= 0.70
                for existing in kept
            ):
                continue
            kept.append(detection)
        return tuple(kept)
