import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "evaluation" / "four_video_validation"
sys.path.insert(0, str(PROJECT))
rf = json.load(open(OUT / "rf_detr_evaluation.json"))
rt = json.load(open(OUT / "rtdetr_evaluation.json"))
e2e = json.load(open(OUT / "end_to_end_validation.json"))

# detector_comparison.json
det_comp = []
for name in rf:
    rf_v = rf[name]; rt_v = rt[name]
    det_comp.append({
        "video": name,
        "rf_detr": {
            "total_detections": rf_v["detection"]["total_detections"],
            "avg_inference_ms": rf_v["detection"]["avg_inference_ms"],
            "median_inference_ms": rf_v["detection"]["median_inference_ms"],
            "p95_inference_ms": rf_v["detection"]["p95_inference_ms"],
            "min_inference_ms": rf_v["detection"]["min_inference_ms"],
            "max_inference_ms": rf_v["detection"]["max_inference_ms"],
            "avg_detections_per_frame": rf_v["detection"]["avg_detections_per_frame"],
            "empty_frames": rf_v["detection"]["empty_frames"],
            "frames_sampled": rf_v["detection"]["frames_sampled"],
            "detections_per_class": rf_v["detection"]["detections_per_class"],
        },
        "rtdetr_v2": {
            "total_detections": rt_v["detection"]["total_detections"],
            "avg_inference_ms": rt_v["detection"]["avg_inference_ms"],
            "median_inference_ms": rt_v["detection"]["median_inference_ms"],
            "p95_inference_ms": rt_v["detection"]["p95_inference_ms"],
            "min_inference_ms": rt_v["detection"]["min_inference_ms"],
            "max_inference_ms": rt_v["detection"]["max_inference_ms"],
            "avg_detections_per_frame": rt_v["detection"]["avg_detections_per_frame"],
            "empty_frames": rt_v["detection"]["empty_frames"],
            "frames_sampled": rt_v["detection"]["frames_sampled"],
            "detections_per_class": rt_v["detection"]["detections_per_class"],
        },
    })
(OUT / "detector_comparison.json").write_text(json.dumps(det_comp, indent=2), encoding="utf-8")

# tracking_evaluation.json
track_eval = []
for name in rf:
    rf_v = rf[name]
    track_eval.append({
        "video": name,
        "model": "rf_detr_nano",
        "frames_processed": rf_v["tracking"]["frames_processed"],
        "processing_seconds": rf_v["tracking"]["processing_seconds"],
        "processing_fps": rf_v["tracking"]["processing_fps"],
        "total_detections": rf_v["tracking"]["total_detections"],
        "avg_detections_per_frame": rf_v["tracking"]["avg_detections_per_frame"],
        "unique_tracks": rf_v["tracking"]["unique_tracks"],
        "track_trajectory_lengths": rf_v["tracking"]["track_trajectory_lengths"],
        "num_trajectories": rf_v["tracking"]["num_trajectories"],
        "in_count": rf_v["tracking"]["in_count"],
        "out_count": rf_v["tracking"]["out_count"],
        "total_crossings": rf_v["tracking"]["total_crossings"],
        "directional_counts": rf_v["tracking"]["directional_counts"],
        "counting_line": rf_v["tracking"]["counting_line"],
    })
(OUT / "tracking_evaluation.json").write_text(json.dumps(track_eval, indent=2), encoding="utf-8")

# counting_evaluation.json
count_eval = []
for name in rf:
    rf_v = rf[name]
    count_eval.append({
        "video": name,
        "in_count": rf_v["tracking"]["in_count"],
        "out_count": rf_v["tracking"]["out_count"],
        "total_crossings": rf_v["tracking"]["total_crossings"],
        "directional_counts": rf_v["tracking"]["directional_counts"],
        "counting_line": rf_v["tracking"]["counting_line"],
        "note": "Counts from first 300 frames with mid-height horizontal line. No real-world ground truth available.",
    })
(OUT / "counting_evaluation.json").write_text(json.dumps(count_eval, indent=2), encoding="utf-8")

# annotation_quality_report.json
ann_qc = []
for name in rf:
    rf_v = rf[name]; rt_v = rt[name]
    ann_qc.append({
        "video": name,
        "rf_detr_qc": {"issue_count": rf_v["qc_issue_count"], "passed": rf_v["qc_passed"]},
        "rtdetr_v2_qc": {"issue_count": rt_v["qc_issue_count"], "passed": rt_v["qc_passed"]},
        "refined_annotations_file": f"{Path(name).stem.replace(' ','_')}_refined_annotations.json",
    })
(OUT / "annotation_quality_report.json").write_text(json.dumps(ann_qc, indent=2), encoding="utf-8")

# performance_benchmark.json
perf = []
for name in rf:
    rf_v = rf[name]; rt_v = rt[name]
    perf.append({
        "video": name,
        "rf_detr": {
            "avg_latency_ms": rf_v["detection"]["avg_inference_ms"],
            "median_latency_ms": rf_v["detection"]["median_inference_ms"],
            "p95_latency_ms": rf_v["detection"]["p95_inference_ms"],
            "min_latency_ms": rf_v["detection"]["min_inference_ms"],
            "max_latency_ms": rf_v["detection"]["max_inference_ms"],
            "effective_fps_pipeline": rf_v["tracking"]["processing_fps"],
            "frames_processed_pipeline": rf_v["tracking"]["frames_processed"],
            "processing_seconds_pipeline": rf_v["tracking"]["processing_seconds"],
        },
        "rtdetr_v2": {
            "avg_latency_ms": rt_v["detection"]["avg_inference_ms"],
            "median_latency_ms": rt_v["detection"]["median_inference_ms"],
            "p95_latency_ms": rt_v["detection"]["p95_inference_ms"],
            "min_latency_ms": rt_v["detection"]["min_inference_ms"],
            "max_latency_ms": rt_v["detection"]["max_inference_ms"],
        },
        "hardware": {"cpu": "Intel i5-8250U (4c/8t)", "ram_gb": 15.9, "gpu": "None (CPU only)", "torch": "2.16.0+cpu"},
    })
(OUT / "performance_benchmark.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")

print("Wrote all JSON reports")
for f in ["detector_comparison.json", "tracking_evaluation.json", "counting_evaluation.json", "annotation_quality_report.json", "performance_benchmark.json"]:
    print(f"  {f}")
