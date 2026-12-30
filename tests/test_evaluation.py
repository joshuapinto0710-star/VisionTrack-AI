"""Tests for evaluation metrics, benchmarking, and reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.benchmarks import measure_callable
from src.evaluation.metrics import (
    TrackingEvaluationResult,
    average_precision,
    evaluate_detections,
    evaluate_tracking,
    iou,
    mean_average_precision,
    precision_recall_f1,
)
from src.evaluation.reports import EvaluationReport, export_report_json, export_report_markdown
from src.exceptions import ValidationError


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (10, 10, 20, 20)) == pytest.approx(0.0)
    assert iou((0, 0, 10, 10), (5, 5, 15, 15)) == pytest.approx(25 / 175)


def test_precision_recall_f1() -> None:
    assert precision_recall_f1(2, 1, 1) == pytest.approx((2 / 3, 2 / 3, 2 / 3))
    assert precision_recall_f1(0, 0, 0) == (0.0, 0.0, 0.0)


def test_empty_predictions_and_ground_truth() -> None:
    result = evaluate_detections([], [])
    assert result.true_positives == 0
    assert result.precision == 0.0
    assert result.recall == 0.0


def test_class_wise_evaluation() -> None:
    predictions = [
        (0, 0, 10, 10, "person", 0.9),
        (20, 20, 30, 30, "car", 0.8),
    ]
    ground_truth = [
        (0, 0, 10, 10, "person"),
        (20, 20, 30, 30, "car"),
        (40, 40, 50, 50, "bus"),
    ]
    result = evaluate_detections(predictions, ground_truth)
    assert result.per_class["person"]["true_positives"] == 1
    assert result.per_class["bus"]["false_negatives"] == 1
    assert result.false_negatives == 1


def test_average_precision_and_map() -> None:
    predictions = [(0, 0, 10, 10, "person", 0.9), (100, 100, 110, 110, "person", 0.5)]
    ground_truth = [(0, 0, 10, 10, "person")]
    ap = average_precision(predictions, ground_truth)
    assert 0.0 < ap <= 1.0
    assert mean_average_precision(predictions, ground_truth) == pytest.approx(ap)


def test_invalid_iou_threshold() -> None:
    with pytest.raises(ValidationError):
        evaluate_detections([], [], iou_threshold=1.5)
    with pytest.raises(ValidationError):
        iou_threshold = 1.5
        average_precision([], [], iou_threshold=iou_threshold)


def test_tracking_metrics() -> None:
    ground_truth = [
        [(1, 0, 0, 10, 10)],
        [(1, 2, 2, 12, 12)],
    ]
    predictions = [
        [(1, 0, 0, 10, 10)],
        [(2, 2, 2, 12, 12)],  # ID switch
    ]
    result = evaluate_tracking(ground_truth, predictions)
    assert isinstance(result, TrackingEvaluationResult)
    assert result.id_switches == 1
    assert result.true_positives == 2
    assert result.mota < 1.0


def test_tracking_empty() -> None:
    result = evaluate_tracking([], [])
    assert result.total_ground_truth == 0
    assert result.mota == 0.0


def test_timing_aggregation_and_warmup() -> None:
    calls = {"count": 0}

    def func() -> None:
        calls["count"] += 1

    result = measure_callable(func, warmup=2, repeats=3)
    assert calls["count"] == 5
    assert result.warmup_iterations == 2
    assert result.repeats == 3
    assert len(result.times_seconds) == 3
    assert result.average_ms >= 0.0


def test_benchmark_result_single_run_warning() -> None:
    result = measure_callable(lambda: None, warmup=0, repeats=1)
    assert any("Single-run" in warning for warning in result.warnings)


def test_report_generation_and_export(tmp_path: Path) -> None:
    report = EvaluationReport(
        configuration={"device": "cpu"},
        detection={"precision": 1.0},
        warnings=["No tracking ground truth."],
    )
    json_path = export_report_json(report, tmp_path / "report.json")
    md_path = export_report_markdown(report, tmp_path / "report.md")
    assert json_path.exists()
    assert md_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["detection"]["precision"] == 1.0
    assert "No tracking ground truth." in payload["warnings"]


def test_invalid_report_path(tmp_path: Path) -> None:
    report = EvaluationReport()
    with pytest.raises(ValidationError):
        export_report_json(report, tmp_path / "report.txt")


def test_idf1_penalises_missed_ground_truth_boxes() -> None:
    ground_truth = [
        [(1, 0, 0, 10, 10), (2, 50, 50, 60, 60)],
        [(1, 2, 2, 12, 12)],
        [(1, 4, 4, 14, 14)],
        [(1, 6, 6, 16, 16)],
    ]
    predictions = [
        [(1, 0, 0, 10, 10)],
        [(1, 2, 2, 12, 12)],
        [(1, 4, 4, 14, 14)],
        [(1, 6, 6, 16, 16)],
    ]
    result = evaluate_tracking(ground_truth, predictions)
    # IDTP = 4. GT 2 is never detected, so IDFN = 1 and IDFP = 0.
    assert result.id_true_positives == 4
    assert result.id_false_negatives == 1
    assert result.id_false_positives == 0
    assert result.id_precision == pytest.approx(1.0)
    assert result.id_recall == pytest.approx(4 / 5)
    assert result.idf1 == pytest.approx(8 / 9)
    assert any("Identity coverage" in warning for warning in result.warnings)


def test_idf1_uses_best_one_to_one_identity_assignment() -> None:
    ground_truth = []
    predictions = []
    for index in range(4):
        x = index * 2.0
        ground_truth.append([(1, x, 0, x + 10, 10), (2, x, 100, x + 10, 110)])
        if index == 1:
            predictions.append([(20, x, 0, x + 10, 10), (10, x, 100, x + 10, 110)])
        else:
            predictions.append([(10, x, 0, x + 10, 10), (20, x, 100, x + 10, 110)])
    result = evaluate_tracking(ground_truth, predictions)
    # Best assignment: GT1 -> pred10 (3 frames) and GT2 -> pred20 (3 frames).
    assert result.id_true_positives == 6
    assert result.id_false_negatives == 2
    assert result.id_false_positives == 2
    assert result.idf1 == pytest.approx(12 / 16)
    assert result.id_switches == 4


def test_all_missed_frames_give_zero_idf1() -> None:
    ground_truth = [[(1, 0, 0, 10, 10)], [(1, 2, 2, 12, 12)]]
    predictions = [[], []]
    result = evaluate_tracking(ground_truth, predictions)
    assert result.idf1 == 0.0
    assert result.id_precision == 0.0
    assert result.id_recall == 0.0
    assert result.true_positives == 0
    assert result.false_negatives == 2
    assert result.mota == pytest.approx(0.0)


def test_fragmentation_counts_interior_gaps_only() -> None:
    ground_truth = [
        [(1, 0, 0, 10, 10)],
        [(1, 2, 0, 12, 10)],
        [(1, 4, 0, 14, 10)],
        [(1, 6, 0, 16, 10)],
        [(1, 8, 0, 18, 10)],
    ]
    predictions = [
        [(1, 0, 0, 10, 10)],
        [(1, 2, 0, 12, 10)],
        [],
        [(1, 6, 0, 16, 10)],
        [],
    ]
    result = evaluate_tracking(ground_truth, predictions)
    assert result.fragments == 1
    assert result.id_switches == 0
    assert result.motp == pytest.approx(1.0)
    assert result.mean_matched_iou == pytest.approx(1.0)
    assert result.mota == pytest.approx(1 - 2 / 5)
    payload = result.to_dict()
    assert payload["mean_matched_iou"] == pytest.approx(1.0)
    assert payload["id_true_positives"] == 3
