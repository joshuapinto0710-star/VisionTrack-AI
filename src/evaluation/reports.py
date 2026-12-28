"""Evaluation report generation and export helpers."""

from __future__ import annotations

import csv
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.exceptions import FileHandlingError, ValidationError
from src.file_utils import resolve_path


def build_environment() -> dict[str, Any]:
    """Collect execution environment information."""
    versions: dict[str, str] = {}
    for package in ("rfdetr", "torch", "opencv-python", "numpy", "psutil"):
        try:
            import importlib.metadata

            versions[package] = importlib.metadata.version(package)
        except Exception:
            versions[package] = "not installed"
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": versions,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@dataclass
class EvaluationReport:
    title: str = "VisionTrack AI Evaluation Report"
    created_at: str = ""
    configuration: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    detection: dict[str, Any] | None = None
    tracking: dict[str, Any] | None = None
    benchmarks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    unavailable_metrics: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(UTC).isoformat()
        if not self.environment:
            self.environment = build_environment()

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "created_at": self.created_at,
            "configuration": self.configuration,
            "dataset": self.dataset,
            "detection": self.detection,
            "tracking": self.tracking,
            "benchmarks": self.benchmarks,
            "warnings": list(self.warnings),
            "unavailable_metrics": list(self.unavailable_metrics),
            "environment": self.environment,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def to_markdown(self) -> str:
        lines: list[str] = []
        lines.append(f"# {self.title}")
        lines.append("")
        lines.append(f"Created: {self.created_at}")
        lines.append("")
        lines.append("## Configuration")
        lines.append("")
        for key, value in self.configuration.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")
        lines.append("## Dataset")
        lines.append("")
        for key, value in self.dataset.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")
        if self.detection is not None:
            lines.append("## Detection metrics")
            lines.append("")
            for key, value in self.detection.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")
        if self.tracking is not None:
            lines.append("## Tracking metrics")
            lines.append("")
            for key, value in self.tracking.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")
        if self.benchmarks:
            lines.append("## Benchmarks")
            lines.append("")
            for benchmark in self.benchmarks:
                lines.append(f"### {benchmark.get('name', 'benchmark')}")
                lines.append("")
                for key, value in benchmark.items():
                    lines.append(f"- **{key}**: {value}")
                lines.append("")
        if self.warnings:
            lines.append("## Warnings")
            lines.append("")
            for warning in self.warnings:
                lines.append(f"- {warning}")
            lines.append("")
        if self.unavailable_metrics:
            lines.append("## Unavailable metrics")
            lines.append("")
            for metric in self.unavailable_metrics:
                lines.append(f"- {metric}")
            lines.append("")
        lines.append("## Environment")
        lines.append("")
        for key, value in self.environment.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")
        return "\n".join(lines)

    def export_json(self, path: str | Path) -> Path:
        return export_report_json(self, path)

    def export_csv(self, path: str | Path) -> Path:
        return export_report_csv(self, path)

    def export_markdown(self, path: str | Path) -> Path:
        return export_report_markdown(self, path)


def _validate_output_path(path: str | Path, expected_suffixes: tuple[str, ...]) -> Path:
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValidationError("Output path must not be empty")
    resolved = resolve_path(path)
    if resolved.suffix.lower() not in expected_suffixes:
        raise ValidationError(
            f"Output path must use one of {', '.join(expected_suffixes)}, got {resolved.suffix!r}"
        )
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FileHandlingError(f"Cannot create output directory: {resolved.parent}") from exc
    return resolved


def export_report_json(report: EvaluationReport, path: str | Path) -> Path:
    resolved = _validate_output_path(path, (".json",))
    try:
        resolved.write_text(report.to_json(), encoding="utf-8")
    except OSError as exc:
        raise FileHandlingError(f"Cannot write report: {resolved}") from exc
    return resolved


def export_report_csv(report: EvaluationReport, path: str | Path) -> Path:
    resolved = _validate_output_path(path, (".csv",))
    rows: list[list[Any]] = [["section", "metric", "value"]]
    for section_name, section in (
        ("configuration", report.configuration),
        ("dataset", report.dataset),
        ("detection", report.detection or {}),
        ("tracking", report.tracking or {}),
    ):
        for key, value in section.items():
            rows.append([section_name, key, value])
    for benchmark in report.benchmarks:
        for key, value in benchmark.items():
            rows.append(["benchmark", key, value])
    for warning in report.warnings:
        rows.append(["warning", "warning", warning])
    for metric in report.unavailable_metrics:
        rows.append(["unavailable", "metric", metric])
    try:
        with resolved.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerows(rows)
    except OSError as exc:
        raise FileHandlingError(f"Cannot write report: {resolved}") from exc
    return resolved


def export_report_markdown(report: EvaluationReport, path: str | Path) -> Path:
    resolved = _validate_output_path(path, (".md", ".markdown"))
    try:
        resolved.write_text(report.to_markdown(), encoding="utf-8")
    except OSError as exc:
        raise FileHandlingError(f"Cannot write report: {resolved}") from exc
    return resolved


def export_report(report: EvaluationReport, path: str | Path, format: str | None = None) -> Path:
    suffix = Path(path).suffix.lower()
    if format is None:
        if suffix == ".json":
            format = "json"
        elif suffix == ".csv":
            format = "csv"
        elif suffix in (".md", ".markdown"):
            format = "markdown"
    if format == "json":
        return export_report_json(report, path)
    if format == "csv":
        return export_report_csv(report, path)
    if format in ("markdown", "md"):
        return export_report_markdown(path, path) if False else export_report_markdown(report, path)
    raise ValidationError("Report format must be json, csv, or markdown")


def save_report(report: EvaluationReport, path: str | Path, format: str | None = None) -> Path:
    return export_report(report, path, format=format)


def generate_report(**kwargs: Any) -> EvaluationReport:
    return EvaluationReport(**kwargs)


# Aliases.
Report = EvaluationReport
EvaluationReportData = EvaluationReport
create_report = generate_report
build_report = generate_report
make_report = generate_report
export_evaluation_report = export_report
save_evaluation_report = save_report
write_report = save_report
render_report = generate_report
