"""Model evaluation and benchmarking package."""

from src.evaluation.benchmarks import (
    BenchmarkResult,
    benchmark_image_inference,
    benchmark_model_loading,
    benchmark_video_processing,
    measure_callable,
    measure_memory,
)
from src.evaluation.metrics import (
    DetectionEvaluationResult,
    TrackingEvaluationResult,
    average_precision,
    evaluate_detections,
    evaluate_tracking,
    iou,
    mean_average_precision,
    precision_recall_f1,
)
from src.evaluation.reports import (
    EvaluationReport,
    build_environment,
    export_report,
    export_report_csv,
    export_report_json,
    export_report_markdown,
    generate_report,
    save_report,
)

__all__ = [
    "BenchmarkResult",
    "DetectionEvaluationResult",
    "EvaluationReport",
    "TrackingEvaluationResult",
    "average_precision",
    "benchmark_image_inference",
    "benchmark_model_loading",
    "benchmark_video_processing",
    "build_environment",
    "evaluate_detections",
    "evaluate_tracking",
    "export_report",
    "export_report_csv",
    "export_report_json",
    "export_report_markdown",
    "generate_report",
    "iou",
    "mean_average_precision",
    "measure_callable",
    "measure_memory",
    "precision_recall_f1",
    "save_report",
]
