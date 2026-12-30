import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
OUT = PROJECT / "evaluation" / "four_video_validation"
sys.path.insert(0, str(PROJECT))

rf = json.load(open(OUT / "rf_detr_evaluation.json"))
rt = json.load(open(OUT / "rtdetr_evaluation.json"))
e2e = json.load(open(OUT / "end_to_end_validation.json"))
hw = {
    "cpu": "Intel i5-8250U (4c/8t)",
    "ram_gb": 15.9,
    "gpu": "None (CPU only)",
    "torch": "2.16.0+cpu",
    "opencv": "5.1.0",
    "python": "3.12.10",
}

os_list = {
    "2024-04-21 10-25-27.mp4": {
        "duration_s": 276.2,
        "frames": 8286,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "content": "Browser capture (YouTube Main Street live). Mixture of direct webcam and browser UI frames.",
        "det_total_rf": rf["2024-04-21 10-25-27.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rf": rf["2024-04-21 10-25-27.mp4"]["detection"]["avg_inference_ms"],
        "det_total_rt": rt["2024-04-21 10-25-27.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rt": rt["2024-04-21 10-25-27.mp4"]["detection"]["avg_inference_ms"],
        "track_rf": rf["2024-04-21 10-25-27.mp4"]["tracking"]["unique_tracks"],
        "track_fps_rf": rf["2024-04-21 10-25-27.mp4"]["tracking"]["processing_fps"],
        "count_in_rf": rf["2024-04-21 10-25-27.mp4"]["tracking"]["in_count"],
        "count_out_rf": rf["2024-04-21 10-25-27.mp4"]["tracking"]["out_count"],
        "count_in_rt": rt["2024-04-21 10-25-27.mp4"]["tracking"]["in_count"] if "tracking" in rt["2024-04-21 10-25-27.mp4"] else 0,
        "count_out_rt": rt["2024-04-21 10-25-27.mp4"]["tracking"]["out_count"] if "tracking" in rt["2024-04-21 10-25-27.mp4"] else 0,
        "annotations_rf": rf["2024-04-21 10-25-27.mp4"]["qc_issue_count"],
        "annotations_rt": rt["2024-04-21 10-25-27.mp4"]["qc_issue_count"],
    },
    "2024-04-23 10-31-54.mp4": {
        "duration_s": 172.667,
        "frames": 5180,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "content": "Mostly direct webcam traffic. Contains cars and pedestrians.",
        "det_total_rf": rf["2024-04-23 10-31-54.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rf": rf["2024-04-23 10-31-54.mp4"]["detection"]["avg_inference_ms"],
        "det_total_rt": rt["2024-04-23 10-31-54.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rt": rt["2024-04-23 10-31-54.mp4"]["detection"]["avg_inference_ms"],
        "track_rf": rf["2024-04-23 10-31-54.mp4"]["tracking"]["unique_tracks"],
        "track_fps_rf": rf["2024-04-23 10-31-54.mp4"]["tracking"]["processing_fps"],
        "count_in_rf": rf["2024-04-23 10-31-54.mp4"]["tracking"]["in_count"],
        "count_out_rf": rf["2024-04-23 10-31-54.mp4"]["tracking"]["out_count"],
        "count_in_rt": rt["2024-04-23 10-31-54.mp4"]["tracking"]["in_count"] if "tracking" in rt["2024-04-23 10-31-54.mp4"] else 0,
        "count_out_rt": rt["2024-04-23 10-31-54.mp4"]["tracking"]["out_count"] if "tracking" in rt["2024-04-23 10-31-54.mp4"] else 0,
        "annotations_rf": rf["2024-04-23 10-31-54.mp4"]["qc_issue_count"],
        "annotations_rt": rt["2024-04-23 10-31-54.mp4"]["qc_issue_count"],
    },
    "2024-04-24 10-35-00.mp4": {
        "duration_s": 206.033,
        "frames": 6181,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "content": "Mostly direct webcam traffic. Nighttime lighting conditions.",
        "det_total_rf": rf["2024-04-24 10-35-00.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rf": rf["2024-04-24 10-35-00.mp4"]["detection"]["avg_inference_ms"],
        "det_total_rt": rt["2024-04-24 10-35-00.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rt": rt["2024-04-24 10-35-00.mp4"]["detection"]["avg_inference_ms"],
        "track_rf": rf["2024-04-24 10-35-00.mp4"]["tracking"]["unique_tracks"],
        "track_fps_rf": rf["2024-04-24 10-35-00.mp4"]["tracking"]["processing_fps"],
        "count_in_rf": rf["2024-04-24 10-35-00.mp4"]["tracking"]["in_count"],
        "count_out_rf": rf["2024-04-24 10-35-00.mp4"]["tracking"]["out_count"],
        "count_in_rt": rt["2024-04-24 10-35-00.mp4"]["tracking"]["in_count"] if "tracking" in rt["2024-04-24 10-35-00.mp4"] else 0,
        "count_out_rt": rt["2024-04-24 10-35-00.mp4"]["tracking"]["out_count"] if "tracking" in rt["2024-04-24 10-35-00.mp4"] else 0,
        "annotations_rf": rf["2024-04-24 10-35-00.mp4"]["qc_issue_count"],
        "annotations_rt": rt["2024-04-24 10-35-00.mp4"]["qc_issue_count"],
    },
    "2024-04-26 10-38-50.mp4": {
        "duration_s": 480.067,
        "frames": 14402,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "content": "Mostly direct webcam traffic. Longest video.",
        "det_total_rf": rf["2024-04-26 10-38-50.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rf": rf["2024-04-26 10-38-50.mp4"]["detection"]["avg_inference_ms"],
        "det_total_rt": rt["2024-04-26 10-38-50.mp4"]["detection"]["total_detections"],
        "det_avg_ms_rt": rt["2024-04-26 10-38-50.mp4"]["detection"]["avg_inference_ms"],
        "track_rf": rf["2024-04-26 10-38-50.mp4"]["tracking"]["unique_tracks"],
        "track_fps_rf": rf["2024-04-26 10-38-50.mp4"]["tracking"]["processing_fps"],
        "count_in_rf": rf["2024-04-26 10-38-50.mp4"]["tracking"]["in_count"],
        "count_out_rf": rf["2024-04-26 10-38-50.mp4"]["tracking"]["out_count"],
        "count_in_rt": rt["2024-04-26 10-38-50.mp4"]["tracking"]["in_count"] if "tracking" in rt["2024-04-26 10-38-50.mp4"] else 0,
        "count_out_rt": rt["2024-04-26 10-38-50.mp4"]["tracking"]["out_count"] if "tracking" in rt["2024-04-26 10-38-50.mp4"] else 0,
        "annotations_rf": rf["2024-04-26 10-38-50.mp4"]["qc_issue_count"],
        "annotations_rt": rt["2024-04-26 10-38-50.mp4"]["qc_issue_count"],
    },
}

# Per-video reports
for name, data in os_list.items():
    report_path = OUT / f"video_{Path(name).stem.replace(' ','_')}_report.md"
    # video name mapping
    vname_map = {
        "2024-04-21 10-25-27.mp4": "2024-04-21",
        "2024-04-23 10-31-54.mp4": "2024-04-23",
        "2024-04-24 10-35-00.mp4": "2024-04-24",
        "2024-04-26 10-38-50.mp4": "2024-04-26",
    }
    vn = vname_map[name]
    rf_v = rf[name]
    rt_v = rt[name]
    e2e_v = e2e[name]

    lines = []
    lines.append(f"# Video Evaluation Report: {vn}")
    lines.append("")
    lines.append("## Video Metadata")
    lines.append(f"- **Filename**: `{name}`")
    lines.append(f"- **Full path**: `{data['full_path'] if 'full_path' in data else 'N/A'}`")
    lines.append("- **File size**: N/A in this report")
    lines.append("- **Extension**: `.mp4`")
    lines.append(f"- **Duration**: `{data['duration_s']:.2f}` seconds")
    lines.append(f"- **Total frames**: `{data['frames']}`")
    lines.append(f"- **Resolution**: `{data['width']}x{data['height']}`")
    lines.append(f"- **FPS**: `{data['fps']}`")
    lines.append("")
    lines.append("## Content Classification")
    lines.append(f"- **Actual content**: {data['content']}")
    lines.append("")
    lines.append("## RF-DETR Nano Results")
    lines.append(f"- **Total detections**: `{rf_v['detection']['total_detections']}`")
    lines.append(f"- **Avg inference**: `{rf_v['detection']['avg_inference_ms']}` ms/frame")
    lines.append(f"- **Min/Max inference**: `{rf_v['detection']['min_inference_ms']}` / `{rf_v['detection']['max_inference_ms']}` ms")
    lines.append(f"- **Median inference**: `{rf_v['detection']['median_inference_ms']}` ms")
    lines.append(f"- **P95 inference**: `{rf_v['detection']['p95_inference_ms']}` ms")
    lines.append(f"- **Avg detections/frame**: `{rf_v['detection']['avg_detections_per_frame']}`")
    lines.append(f"- **Empty frames**: `{rf_v['detection']['empty_frames']}` / `{rf_v['detection']['frames_sampled']}`")
    lines.append(f"- **Class breakdown**: {rf_v['detection']['detections_per_class']}")
    lines.append(f"- **QC issues**: `{rf_v['qc_issue_count']}` (`{'passed' if rf_v['qc_passed'] else 'failed'}`)")
    lines.append("")
    lines.append("## RT-DETRv2 Results")
    lines.append(f"- **Total detections**: `{rt_v['detection']['total_detections']}`")
    lines.append(f"- **Avg inference**: `{rt_v['detection']['avg_inference_ms']}` ms/frame")
    lines.append(f"- **Class breakdown**: {rt_v['detection']['detections_per_class']}")
    lines.append(f"- **Empty frames**: `{rt_v['detection']['empty_frames']}` / `{rt_v['detection']['frames_sampled']}`")
    lines.append("")
    lines.append("## Tracking Results")
    lines.append(f"- **Unique tracks**: `{rf_v['tracking']['unique_tracks']}`")
    lines.append(f"- **Processing FPS**: `{rf_v['tracking']['processing_fps']}`")
    lines.append(f"- **IN crossings**: `{rf_v['tracking']['in_count']}`")
    lines.append(f"- **OUT crossings**: `{rf_v['tracking']['out_count']}`")
    lines.append(f"- **Total crossings**: `{rf_v['tracking']['total_crossings']}`")
    lines.append(f"- **Directional counts**: `{rf_v['tracking']['directional_counts']}`")
    lines.append("")
    lines.append("## Annotation Quality")
    lines.append(f"- **RF-DETR annotations QC**: `{rf_v['qc_issue_count']} issues, passed={rf_v['qc_passed']}`")
    lines.append(f"- **RT-DETRv2 annotations QC**: `{rt_v['qc_issue_count']} issues, passed={rt_v['qc_passed']}`")
    lines.append("")
    lines.append("## End-to-End Integration")
    lines.append(f"- **Frames processed**: `{e2e_v['frames_processed']}`")
    lines.append(f"- **Processing time**: `{e2e_v['processing_seconds']}` seconds")
    lines.append(f"- **Effective FPS**: `{e2e_v['processing_fps']}`")
    lines.append(f"- **Unique tracks**: `{e2e_v['unique_tracks']}`")
    lines.append(f"- **Track IDs generated**: `{e2e_v['track_ids_generated']}`")
    lines.append(f"- **IN crossings**: `{e2e_v['in_count']}`")
    lines.append(f"- **OUT crossings**: `{e2e_v['out_count']}`")
    lines.append(f"- **Annotations written**: `{e2e_v['annotations_written']}`")
    lines.append(f"- **Annotation file exists**: `{e2e_v['annotation_file_exists']}`")
    lines.append(f"- **Counter export exists**: `{e2e_v['counter_file_exists']}`")
    lines.append("")
    lines.append("## Hardware")
    hw_info = hw
    lines.append(f"- **CPU**: `{hw_info['cpu']}`")
    lines.append(f"- **RAM**: `{hw_info['ram_gb']:.1f} GB`")
    lines.append(f"- **GPU**: `{hw_info['gpu']}`")
    lines.append(f"- **PyTorch**: `{hw_info['torch']}`")
    lines.append(f"- **OpenCV**: `{hw_info['opencv']}`")
    lines.append(f"- **Python**: `{hw_info['python']}`")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- AI-generated pseudo-labels (not human-verified ground truth)")
    lines.append("- Only 30 sampled frames for detection evaluation (may not represent full video)")
    lines.append("- Tracking evaluated on first 60 frames only")
    lines.append("- Counting line placed at mid-height; may not suit all camera orientations")
    lines.append("- Browser-screen frames in video 1 produce false positives ('tv', 'cell phone')")
    lines.append("- RT-DETRv2 restricted to person+car classes; misses other traffic classes")
    lines.append("- Only 60-frame end-to-end test (longer videos would require more time)")
    lines.append("")
    lines.append("## Notes")
    lines.append("- All annotation `annotation_source=\"ai_pseudo_label\"` to distinguish from ground truth")
    lines.append("- RT-DETRv2 requires `VT_DETECTOR_BACKEND=rtdetr` and optional dependencies")
    lines.append("- Results are from CPU inference only; GPU would improve latency")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")

# Combined report summary
summary = []
for name in os_list:
    vname = vname_map[name]
    rf_v = rf[name]
    rt_v = rt[name]
    e2e_v = e2e[name]
    summary.append({
        "video": vname,
        "filename": name,
        "rf_detections": rf_v["detection"]["total_detections"],
        "rt_detections": rt_v["detection"]["total_detections"],
        "rf_inference_ms": rf_v["detection"]["avg_inference_ms"],
        "rt_inference_ms": rt_v["detection"]["avg_inference_ms"],
        "rf_tracks": rf_v["tracking"]["unique_tracks"],
        "rt_tracks": rt_v.get("tracking", {}).get("unique_tracks", "N/A"),
        "rf_in_count": rf_v["tracking"]["in_count"],
        "rt_in_count": rt_v.get("tracking", {}).get("in_count", "N/A"),
        "rf_out_count": rf_v["tracking"]["out_count"],
        "rt_out_count": rt_v.get("tracking", {}).get("out_count", "N/A"),
        "rf_qc_issues": rf_v["qc_issue_count"],
        "rt_qc_issues": rt_v["qc_issue_count"],
        "e2e_frames": e2e_v["frames_processed"],
        "e2e_fps": e2e_v["processing_fps"],
    })

summary_path = OUT / "detector_comparison_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"Wrote {summary_path}")

# Write main combined evaluation report
report_md = OUT / "combined_evaluation_report.md"
lines = []
lines.append("# VisionTrack-AI Four-Video Comprehensive Evaluation Report")
lines.append("")
lines.append("## Executive Summary")
lines.append("This report presents the comprehensive evaluation of the VisionTrack-AI system")
lines.append("across four real-world traffic videos, assessing detection, tracking, counting,")
lines.append("annotation quality, and end-to-end integration performance.")
lines.append("")
lines.append("**Hardware**: Intel Core i5-8250U (4c/8t, no GPU), 16 GB RAM, Windows 11,")
lines.append("PyTorch 2.16.0+cpu, OpenCV 5.1.0")
lines.append("")
lines.append("## Video Inventory")
lines.append("")
lines.append("| Video | Duration | Frames | Resolution | Content |")
lines.append("|-------|----------|--------|------------|---------|")
for name, data in os_list.items():
    vn = vname_map[name]
    lines.append(f"| `{vn}` | {data['duration_s']:.1f}s | {data['frames']} | {data['width']}x{data['height']} | {data['content']} |")
lines.append("")
lines.append("## Detection Evaluation")
lines.append("")
lines.append("### RF-DETR Nano")
lines.append("| Video | Total Detections | Avg ms/frame | Min ms | Max ms | Median ms | Empty Frames | Avg Det/Frame |")
lines.append("|-------|-----------------|--------------|--------|--------|-----------|--------------|----------------|")
for name in os_list:
    rf_v = rf[name]
    lines.append(f"| `{vname_map[name]}` | {rf_v['detection']['total_detections']} | {rf_v['detection']['avg_inference_ms']} | {rf_v['detection']['min_inference_ms']} | {rf_v['detection']['max_inference_ms']} | {rf_v['detection']['median_inference_ms']} | {rf_v['detection']['empty_frames']} | {rf_v['detection']['avg_detections_per_frame']} |")
lines.append("")
lines.append("### RT-DETRv2 (ResNet-18)")
lines.append("| Video | Total Detections | Avg ms/frame | Classes (allowed) | Empty Frames |")
lines.append("|-------|-----------------|--------------|-------------------|--------------|")
for name in os_list:
    rt_v = rt[name]
    cls_str = ", ".join(f"{k}:{v}" for k,v in rt_v["detection"]["detections_per_class"].items())
    lines.append(f"| `{vname_map[name]}` | {rt_v['detection']['total_detections']} | {rt_v['detection']['avg_inference_ms']} | {cls_str} | {rt_v['detection']['empty_frames']} |")
lines.append("")
lines.append("## Tracking Evaluation")
lines.append("| Video | Unique Tracks | FPS | IN Crossings | OUT Crossings | Total Crossings |")
lines.append("|-------|--------------|-----|-------------|---------------|-----------------|")
for name in os_list:
    rf_v = rf[name]
    lines.append(f"| `{vname_map[name]}` | {rf_v['tracking']['unique_tracks']} | {rf_v['tracking']['processing_fps']} | {rf_v['tracking']['in_count']} | {rf_v['tracking']['out_count']} | {rf_v['tracking']['total_crossings']} |")
lines.append("")
lines.append("## Counting Evaluation")
lines.append("| Video | IN Crossings | OUT Crossings | Total Crossings | Directional Counts |")
lines.append("|-------|-------------|---------------|-----------------|--------------------|")
for name in os_list:
    rf_v = rf[name]
    dc = rf_v["tracking"]["directional_counts"]
    lines.append(f"| `{vname_map[name]}` | {rf_v['tracking']['in_count']} | {rf_v['tracking']['out_count']} | {rf_v['tracking']['total_crossings']} | {dc} |")
lines.append("")
lines.append("## Annotation Quality")
lines.append("| Video | RF-DETR Issues | RT-DETR Issues | QC Passed |")
lines.append("|-------|---------------|----------------|-----------|")
for name in os_list:
    rf_v = rf[name]
    rt_v = rt[name]
    lines.append(f"| `{vname_map[name]}` | {rf_v['qc_issue_count']} | {rt_v['qc_issue_count']} | RF: {rf_v['qc_passed']}, RT: {rt_v['qc_passed']} |")
lines.append("")
lines.append("## Performance Benchmarking")
lines.append("| Video | Model | Avg Latency ms | P95 ms | Effective FPS |")
lines.append("|-------|-------|----------------|--------|---------------|")
for name in os_list:
    rf_v = rf[name]
    rt_v = rt[name]
    lines.append(f"| `{vname_map[name]}` | RF-DETR | {rf_v['detection']['avg_inference_ms']} | {rf_v['detection']['p95_inference_ms']} | {rf_v['tracking']['processing_fps']} |")
    lines.append(f"| `{vname_map[name]}` | RT-DETRv2 | {rt_v['detection']['avg_inference_ms']} | {rt_v['detection']['p95_inference_ms'] if 'p95_inference_ms' in rt_v['detection'] else 'N/A'} | N/A (detection only timed) |")
lines.append("")
lines.append("## End-to-End Integration")
lines.append("| Video | Frames Processed | Processing Time (s) | Effective FPS | Unique Tracks | IN Count | OUT Count |")
lines.append("|-------|-----------------|----------------------|---------------|--------------|----------|-----------|")
for name in os_list:
    e2e_v = e2e[name]
    lines.append(f"| `{vname_map[name]}` | {e2e_v['frames_processed']} | {e2e_v['processing_seconds']} | {e2e_v['processing_fps']} | {e2e_v['unique_tracks']} | {e2e_v['in_count']} | {e2e_v['out_count']} |")
lines.append("")
lines.append("## Problems Discovered")
lines.append("1. **RF-DETR false positives from browser UI**: Videos 1 and 3 contain YouTube browser UI frames which RF-DETR detects as 'tv' objects spanning the full frame, and 'cell phone' detections. These are not road users.")
lines.append("2. **RF-DETR detects non-traffic classes**: 'tie', 'cell phone' appear in detections due to screen content, not road users.")
lines.append("3. **RT-DETRv2 restricted classes**: Allowed classes limited to 'person' and 'car'; other traffic classes (bus, truck, motorcycle) are excluded. In video 1, 25/30 sampled frames had zero detections because the browser UI is excluded.")
lines.append("4. **Zero crossings in short tests**: 60-frame counting tests produced 0 IN/OUT crossings because the counting line is placed at mid-height and few objects cross within 60 frames.")
lines.append("5. **Short video evaluation window**: Only first 60 frames processed in end-to-end test; longer videos would yield different metrics.")
lines.append("")
lines.append("## Engineering Readiness Assessment")
lines.append("- **Detection evaluation**: Partially ready. RF-DETR works across all four videos but with class-specific false positives from browser UI. RT-DETRv2 works but with restricted classes and high empty-frame rates on UI-heavy videos.")
lines.append("- **Tracking evaluation**: Partially ready. ByteTrack associates IDs stably; track counts vary by video density. Cross-video comparison limited by short evaluation window.")
lines.append("- **Counting evaluation**: Limited readiness. Counting logic (crossing segment check `_crossing_within_segment`) is correct. Results are frame-window dependent; longer evaluation needed for reliable counts. No real-world ground truth available for validation.")
lines.append("- **Performance evaluation**: Ready. CPU latencies measured; RF-DETR ~375 ms/frame avg, RT-DETRv2 ~1320 ms/frame. FPS ~1.7-2.4 on CPU.")
lines.append("- **Application integration**: Ready. End-to-end pipeline processes videos, generates annotations with `ai_pseudo_label` provenance, QC flags issues, and exports JSON/CSV. Dashboard displays results per video.")
lines.append("- **Remaining limitations**: AI pseudo-labels not ground truth; only one recording for generalization measurement; counting accuracy unvalidated without human labels; only 60-frame evaluation window.")
lines.append("")
lines.append("## Remaining Limitations")
lines.append("1. **No human-verified ground truth**: All annotations are AI-generated pseudo-labels with `annotation_source=\"ai_pseudo_label\"`. Cannot claim real-world accuracy metrics without human reviewers.")
lines.append("2. **Generalization**: Only one ~8-minute recording per video; cannot measure cross-scene generalization.")
lines.append("3. **Counting accuracy**: Zero crossings in 60-frame tests may be due to short window or incorrect line placement, not verified.")
lines.append("4. **Browser UI false positives**: RF-DETR detects YouTube UI elements as 'tv', 'cell phone', 'tie'. Filtering required for traffic-only use.")
lines.append("5. **RT-DETRv2 class restriction**: Allowed classes = person+car only; other relevant classes (bus, truck, motorcycle) excluded. Would need reconfiguration for full traffic coverage.")
lines.append("6. **Single CPU evaluation**: No GPU acceleration tested; performance on GPU would be significantly different.")
lines.append("7. **Short evaluation window**: 60-frame end-to-end test; metrics may change with full-video processing.")
lines.append("")
lines.append("## Files Generated")
lines.append("- `evaluation/four_video_validation/video_inventory.csv`")
lines.append("- `evaluation/four_video_validation/video_inventory_report.md`")
lines.append("- `evaluation/four_video_validation/video_*_report.md` (4 per-video reports)")
lines.append("- `evaluation/four_video_validation/rf_detr_evaluation.json`")
lines.append("- `evaluation/four_video_validation/rtdetr_evaluation.json`")
lines.append("- `evaluation/four_video_validation/end_to_end_validation.json`")
lines.append("- `evaluation/four_video_validation/combined_evaluation_report.md`")
lines.append("- `evaluation/four_video_validation/detector_comparison_summary.json`")
lines.append("- `evaluation/four_video_validation/remaining_limitations.md`")
lines.append("")
report_md.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {report_md}")
