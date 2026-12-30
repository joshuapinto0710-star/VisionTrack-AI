"""Optional RT-DETRv2 ResNet-18 detector.

This module is intentionally separate from the default RF-DETR detector. It uses
the already verified Apache-2.0 RT-DETRv2 checkpoint and keeps all
model-specific preprocessing inside this file.
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from config.settings import Settings
from src.detection.detector import (
    Detection,
    DetectionResult,
    ProcessingStatus,
)
from src.detection.preprocessing import load_image, validate_frame
from src.exceptions import ConfigurationError, ModelError, ProcessingError, ValidationError
from src.logging_utils import get_logger

logger = get_logger("detection.rtdetr_detector")

RTDETR_CHECKPOINT_NAME = "model.safetensors"
RTDETR_CHECKPOINT_SHA256 = "d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115"


@dataclass(frozen=True)
class RTDetrLoadedModel:
    """Processor and model loaded from the pinned RT-DETRv2 checkpoint."""

    processor: Any
    model: Any


def _default_model_factory(model_dir: Path) -> RTDetrLoadedModel:
    try:
        from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection
    except ImportError as exc:
        raise ModelError(
            "RT-DETRv2 requires optional dependencies that are not installed: "
            "transformers and torch. Install them in an environment compatible "
            "with the project's CPU PyTorch build."
        ) from exc

    try:
        processor = RTDetrImageProcessor.from_pretrained(str(model_dir))
        model = RTDetrV2ForObjectDetection.from_pretrained(str(model_dir))
    except Exception as exc:
        raise ModelError(f"Failed to load RT-DETRv2 from {model_dir}: {exc}") from exc
    model.eval()
    with contextlib.suppress(Exception):
        model.to("cpu")
    return RTDetrLoadedModel(processor=processor, model=model)


class RTDetrDetector:
    """RT-DETRv2 detector with the same public interface as ``Detector``."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_factory: Any = None,
    ) -> None:
        self.settings = settings
        self.settings.validate()
        self._validate_configuration()
        self._model_factory = model_factory or (lambda path: _default_model_factory(path))
        self._loaded_model: RTDetrLoadedModel | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded_model is not None

    def _validate_configuration(self) -> None:
        backend = getattr(self.settings, "detector_backend", "rtdetr")
        if backend != "rtdetr":
            raise ConfigurationError(
                f"RTDetrDetector requires detector_backend='rtdetr', got {backend!r}"
            )
        model_dir = getattr(self.settings, "rtdetr_model_dir", None)
        if model_dir is None:
            raise ConfigurationError("rtdetr_model_dir must be configured")
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise ConfigurationError(f"RT-DETRv2 model directory not found: {model_dir}")

    @property
    def model_dir(self) -> Path:
        return Path(self.settings.rtdetr_model_dir)

    def _verify_checkpoint(self) -> None:
        checkpoint = self.model_dir / RTDETR_CHECKPOINT_NAME
        if not checkpoint.is_file():
            raise ModelError(
                f"RT-DETRv2 checkpoint not found: {checkpoint}\n"
                "Use the already downloaded checkpoint under "
                "evaluation/real_world_annotation/results/experiment_06_rtdetrv2/model/."
            )
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != RTDETR_CHECKPOINT_SHA256:
            raise ModelError(
                f"RT-DETRv2 checkpoint SHA-256 mismatch: got {digest}, "
                f"expected {RTDETR_CHECKPOINT_SHA256}"
            )

    def load(self) -> RTDetrLoadedModel:
        if self._loaded_model is not None:
            return self._loaded_model
        self._verify_checkpoint()
        try:
            loaded = self._model_factory(self.model_dir)
        except Exception as exc:
            raise ModelError(f"Failed to load RT-DETRv2: {exc}") from exc
        if not hasattr(loaded, "processor") or not hasattr(loaded, "model"):
            raise ModelError("RT-DETRv2 model factory returned an invalid object")
        self._loaded_model = loaded
        logger.info("Loaded RT-DETRv2 from %s", self.model_dir)
        return loaded

    def unload(self) -> None:
        if self._loaded_model is not None:
            self._loaded_model = None
            logger.info("Unloaded RT-DETRv2")

    def detect(
        self,
        image: Any,
        *,
        confidence: float | None = None,
        source_path: Path | None = None,
    ) -> DetectionResult:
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

        threshold = self.settings.rtdetr_confidence_threshold if confidence is None else confidence
        loaded = self.load()
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        start = time.perf_counter()
        try:
            import torch

            inputs = loaded.processor(images=rgb_frame, return_tensors="pt")
            with torch.no_grad():
                outputs = loaded.model(**inputs)
            raw_results = loaded.processor.post_process_object_detection(
                outputs,
                target_sizes=torch.tensor([(height, width)]),
                threshold=threshold,
            )
        except Exception as exc:
            raise ProcessingError(f"RT-DETRv2 detection failed: {exc}") from exc
        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

        detections = self._extract_detections(raw_results, threshold, width, height)
        if not detections:
            raw_count = self._count_raw_candidates(raw_results, threshold)
            allowed = getattr(self.settings, "target_classes", ()) or getattr(
                self.settings, "rtdetr_allowed_classes", ()
            )
            logger.warning(
                "RT-DETRv2 returned 0 detections at confidence %.2f "
                "(%d raw boxes at or above the threshold before the class filter; "
                "allowed classes: %s). A different threshold or class list may be needed.",
                threshold,
                raw_count,
                ", ".join(str(label) for label in allowed) or "all",
            )
        status = ProcessingStatus.SUCCESS if detections else ProcessingStatus.NO_DETECTIONS
        return DetectionResult(
            image_path=resolved_source,
            image_width=int(width),
            image_height=int(height),
            detections=detections,
            inference_ms=inference_ms,
            model_name="rtdetr-v2-r18vd",
            device="cpu",
            status=status,
        )

    @staticmethod
    def _count_raw_candidates(raw_results: Any, threshold: float) -> int:
        """Count boxes at or above the threshold before the class filter."""
        results = raw_results if isinstance(raw_results, (list, tuple)) else [raw_results]
        if not results:
            return 0
        result = results[0]
        scores = result.get("scores", []) if hasattr(result, "get") else result["scores"]
        return sum(1 for value in scores if float(value) >= threshold)

    def _extract_detections(
        self,
        raw_results: Any,
        threshold: float,
        width: int,
        height: int,
    ) -> tuple[Detection, ...]:
        results = raw_results if isinstance(raw_results, (list, tuple)) else [raw_results]
        if not results:
            return ()
        result = results[0]
        get_result = getattr(result, "get", None)
        scores = get_result("scores", []) if get_result is not None else result["scores"]
        labels = result.get("labels", []) if hasattr(result, "get") else result["labels"]
        boxes = result.get("boxes", []) if hasattr(result, "get") else result["boxes"]
        target_classes = {
            str(label).strip().lower()
            for label in getattr(self.settings, "target_classes", ())
            if str(label).strip()
        }
        allowed = (
            target_classes
            if target_classes
            else {
                str(label).strip().lower()
                for label in getattr(self.settings, "rtdetr_allowed_classes", ("person", "car"))
            }
        )
        id2label = getattr(self._loaded_model.model.config, "id2label", {})
        detections: list[Detection] = []
        for score_value, label_value, box in zip(scores, labels, boxes, strict=False):
            score = float(score_value)
            if score < threshold:
                continue
            class_id = int(label_value)
            label = str(id2label.get(class_id, class_id))
            if allowed and label.strip().lower() not in allowed:
                continue
            x1, y1, x2, y2 = (float(value) for value in box.tolist())
            x1 = min(max(x1, 0.0), float(width))
            y1 = min(max(y1, 0.0), float(height))
            x2 = min(max(x2, 0.0), float(width))
            y2 = min(max(y2, 0.0), float(height))
            if x2 <= x1 or y2 <= y1:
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
        return tuple(detections)
