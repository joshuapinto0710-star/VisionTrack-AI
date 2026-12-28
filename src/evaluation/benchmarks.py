"""Performance benchmarking helpers for VisionTrack AI."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import Settings, load_settings
from src.detection.detector import Detector
from src.processing.video_processor import process_video


def _now() -> float:
    return time.perf_counter()


def _stats(times: list[float]) -> dict[str, Any]:
    if not times:
        return {
            "count": 0,
            "average_seconds": 0.0,
            "median_seconds": 0.0,
            "min_seconds": 0.0,
            "max_seconds": 0.0,
            "average_ms": 0.0,
            "median_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(times),
        "average_seconds": float(statistics.fmean(times)),
        "median_seconds": float(statistics.median(times)),
        "min_seconds": float(min(times)),
        "max_seconds": float(max(times)),
        "average_ms": float(statistics.fmean(times) * 1000.0),
        "median_ms": float(statistics.median(times) * 1000.0),
        "min_ms": float(min(times) * 1000.0),
        "max_ms": float(max(times) * 1000.0),
    }


@dataclass
class BenchmarkResult:
    name: str
    warmup_iterations: int = 0
    repeats: int = 0
    times_seconds: list[float] = field(default_factory=list)
    average_seconds: float = 0.0
    median_seconds: float = 0.0
    min_seconds: float = 0.0
    max_seconds: float = 0.0
    average_ms: float = 0.0
    median_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    frames_processed: int = 0
    processing_fps: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "warmup_iterations": self.warmup_iterations,
            "repeats": self.repeats,
            "times_seconds": list(self.times_seconds),
            "average_seconds": self.average_seconds,
            "median_seconds": self.median_seconds,
            "min_seconds": self.min_seconds,
            "max_seconds": self.max_seconds,
            "average_ms": self.average_ms,
            "median_ms": self.median_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "frames_processed": self.frames_processed,
            "processing_fps": self.processing_fps,
            "metadata": self.metadata,
            "warnings": list(self.warnings),
        }


def measure_callable(
    func: Callable[[], Any],
    *,
    warmup: int = 0,
    repeats: int = 1,
    name: str = "callable",
) -> BenchmarkResult:
    """Measure a callable with warm-up and repeated runs."""
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    warnings: list[str] = []
    if repeats == 1:
        warnings.append(
            "Single-run measurement; averages and medians are not statistically robust."
        )

    for _ in range(warmup):
        func()

    times: list[float] = []
    for _ in range(repeats):
        start = _now()
        func()
        times.append(_now() - start)

    stats = _stats(times)
    result = BenchmarkResult(
        name=name,
        warmup_iterations=warmup,
        repeats=repeats,
        times_seconds=times,
        average_seconds=stats["average_seconds"],
        median_seconds=stats["median_seconds"],
        min_seconds=stats["min_seconds"],
        max_seconds=stats["max_seconds"],
        average_ms=stats["average_ms"],
        median_ms=stats["median_ms"],
        min_ms=stats["min_ms"],
        max_ms=stats["max_ms"],
        warnings=warnings,
    )
    return result


def measure_memory(func: Callable[[], Any]) -> dict[str, Any]:
    """Measure Python and process memory for one callable invocation."""
    import tracemalloc

    tracemalloc.start()
    rss_before = None
    try:
        import psutil

        rss_before = psutil.Process().memory_info().rss
    except Exception:
        rss_before = None
    result = func()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = None
    try:
        import psutil

        rss_after = psutil.Process().memory_info().rss
    except Exception:
        rss_after = None
    return {
        "result": result,
        "python_peak_mb": peak / (1024 * 1024),
        "python_current_mb": current / (1024 * 1024),
        "rss_before_mb": (rss_before / (1024 * 1024)) if rss_before is not None else None,
        "rss_after_mb": (rss_after / (1024 * 1024)) if rss_after is not None else None,
    }


def benchmark_model_loading(
    settings: Settings | None = None,
    *,
    warmup: int = 0,
    repeats: int = 1,
    model_factory: Any = None,
) -> BenchmarkResult:
    """Benchmark model loading time separately from inference."""
    active = settings or load_settings()

    def load_once() -> None:
        detector = Detector(active, model_factory=model_factory)
        detector.load()
        detector.unload()

    result = measure_callable(load_once, warmup=warmup, repeats=repeats, name="model_loading")
    result.metadata = {
        "model_name": active.model_name,
        "model_path": str(active.model_path),
        "device": active.device,
    }
    if repeats == 1:
        result.warnings = list(result.warnings)
    return result


def benchmark_image_inference(
    detector: Detector,
    image: Any,
    *,
    warmup: int = 0,
    repeats: int = 1,
) -> BenchmarkResult:
    """Benchmark image inference time."""

    def run_once() -> None:
        detector.detect(image)

    result = measure_callable(run_once, warmup=warmup, repeats=repeats, name="image_inference")
    result.metadata = {
        "device": detector.settings.device,
        "model_name": detector.settings.model_name,
        "confidence_threshold": detector.settings.confidence_threshold,
    }
    return result


def benchmark_warm_inference(
    detector: Detector,
    image: Any,
    *,
    warmup: int = 1,
    repeats: int = 1,
) -> BenchmarkResult:
    """Benchmark warm image inference after at least one warm-up run."""
    if warmup < 1:
        warmup = 1
    return benchmark_image_inference(detector, image, warmup=warmup, repeats=repeats)


def benchmark_video_processing(
    video_path: str | Path,
    settings: Settings | None = None,
    *,
    detector: Any = None,
    tracking: bool = False,
    analytics: bool = False,
    warmup: int = 0,
    repeats: int = 1,
    output_filename: str | None = None,
) -> BenchmarkResult:
    """Benchmark frame-by-frame video processing."""
    active = settings or load_settings()
    frames_processed = 0
    processing_fps = 0.0
    warnings: list[str] = []
    if repeats == 1:
        warnings.append(
            "Single-run measurement; averages and medians are not statistically robust."
        )

    def run_once() -> None:
        nonlocal frames_processed, processing_fps
        result = process_video(
            video_path,
            active,
            detector=detector,
            tracking=tracking,
            analytics=analytics,
            output_filename=output_filename,
        )
        frames_processed = result.frames_processed
        processing_fps = result.processing_fps

    for _ in range(warmup):
        run_once()

    measured_times: list[float] = []
    for _ in range(repeats):
        start = _now()
        run_once()
        measured_times.append(_now() - start)

    stats = _stats(measured_times)
    result = BenchmarkResult(
        name="video_processing",
        warmup_iterations=warmup,
        repeats=repeats,
        times_seconds=measured_times,
        average_seconds=stats["average_seconds"],
        median_seconds=stats["median_seconds"],
        min_seconds=stats["min_seconds"],
        max_seconds=stats["max_seconds"],
        average_ms=stats["average_ms"],
        median_ms=stats["median_ms"],
        min_ms=stats["min_ms"],
        max_ms=stats["max_ms"],
        frames_processed=frames_processed,
        processing_fps=processing_fps,
        metadata={
            "video_path": str(video_path),
            "device": active.device,
            "model_name": active.model_name,
            "tracking": tracking,
            "analytics": analytics,
        },
        warnings=warnings,
    )
    return result


def benchmark_summary(result: BenchmarkResult) -> dict[str, Any]:
    return result.to_dict()


# Aliases.
Benchmark = BenchmarkResult
run_benchmark = measure_callable
measure_time = measure_callable
time_callable = measure_callable
benchmark_callable = measure_callable
benchmark_function = measure_callable
benchmark_inference = benchmark_image_inference
benchmark_loading = benchmark_model_loading
benchmark_video = benchmark_video_processing
