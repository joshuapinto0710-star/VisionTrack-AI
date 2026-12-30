"""Build the final engineering completion evidence JSON files.

Reads the raw evidence files in evaluation/final_engineering_completion/ and
writes tracking_reliability_results.json and performance_results.json.
The counting evidence is built after crossing_investigation.json is available.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.processing.performance import PRESETS  # noqa: E402

OUT_DIR = ROOT / "evaluation" / "final_engineering_completion"
ULT = ROOT / "evaluation" / "ultimate_release_candidate"


def load(name: str, base: Path = OUT_DIR) -> dict:
    return json.loads((base / name).read_text(encoding="utf-8"))


def threshold_summary(data: dict) -> dict:
    summary: dict = {
        "backend": data["backend"],
        "frames": data["frame_count"],
        "start_frame": data["start_frame"],
        "per_threshold": {},
    }
    for entry in data["per_threshold"]:
        frames = entry["frames"]
        confidences = [c for frame in frames for c in frame["confidence"]]
        class_counts: dict[str, int] = {}
        classes: dict[str, list[float]] = {}
        for frame in frames:
            for item in frame["classes"]:
                label = item["label"]
                class_counts[label] = class_counts.get(label, 0) + 1
                classes.setdefault(label, []).append(item["confidence"])
        summary["per_threshold"][str(entry["threshold"])] = {
            "detections": sum(frame["count"] for frame in frames),
            "frames_without_detections": sum(1 for frame in frames if frame["count"] == 0),
            "min_confidence": min(confidences) if confidences else None,
            "max_confidence": max(confidences) if confidences else None,
            "class_counts": class_counts,
        }
    summary["image_vs_frame_equivalent"] = data["image_vs_frame_equivalent"]
    summary["sample_frame"] = data["sample_frame"]
    return summary


def main() -> int:
    rf_track = load("_tracking_rf.json")
    rt_track = load("_tracking_rt.json")
    configs = load("_configs_rf.json")
    thr_rf = load("_thresholds_rf.json")
    thr_rt = load("_thresholds_rt.json")
    webcam = load("webcam_run.json")
    det_bench = load("detector_benchmark.json", ULT)
    perf_bench = load("performance_benchmark.json", ULT)

    config_rows = []
    for item in configs["results"]:
        row = {"config": item["config"], "thresholds": item["thresholds"]}
        for video_key in ("april23", "april26"):
            data = item["per_video"][video_key]
            row[video_key] = {
                key: data[key]
                for key in (
                    "frames",
                    "detections_total",
                    "detections_high",
                    "detections_low",
                    "tracks_created",
                    "tracks_activated",
                    "tentative_removed",
                    "duplicates_removed",
                    "tracks_lost",
                    "tracks_refound",
                    "tracks_confirmed",
                    "tracks_hits_2_4",
                    "tracks_hits_5_29",
                    "tracks_hits_30_plus",
                    "max_track_hits",
                    "mean_track_hits",
                    "max_active_tracks",
                    "processing_fps",
                )
            }
        config_rows.append(row)

    comparison = {}
    for video in rf_track["per_video"]:
        a = rf_track["per_video"][video]
        b = rt_track["per_video"][video]
        comparison[video] = {
            "unique_tracks": {"rf_detr": a["unique_tracks"], "rtdetr": b["unique_tracks"]},
            "max_active_tracks": {
                "rf_detr": a["max_active_tracks"],
                "rtdetr": b["max_active_tracks"],
            },
            "total_detections": {
                "rf_detr": a["total_detections"],
                "rtdetr": b["total_detections"],
            },
            "detections_high": {
                "rf_detr": a["tracking_diagnostics"]["detections_high"],
                "rtdetr": b["tracking_diagnostics"]["detections_high"],
            },
            "detections_low": {
                "rf_detr": a["tracking_diagnostics"]["detections_low"],
                "rtdetr": b["tracking_diagnostics"]["detections_low"],
            },
            "tentative_removed": {
                "rf_detr": a["tracking_diagnostics"]["tentative_removed"],
                "rtdetr": b["tracking_diagnostics"]["tentative_removed"],
            },
            "short_tracks_hits_2_4": {
                "rf_detr": a["tracking_diagnostics"]["tracks_hits_2_4"],
                "rtdetr": b["tracking_diagnostics"]["tracks_hits_2_4"],
            },
            "average_inference_ms": {
                "rf_detr": a["average_inference_ms"],
                "rtdetr": b["average_inference_ms"],
            },
            "processing_fps": {
                "rf_detr": a["processing_fps"],
                "rtdetr": b["processing_fps"],
            },
            "unique_counts": {"rf_detr": a["unique_counts"], "rtdetr": b["unique_counts"]},
        }

    tracking_payload = {
        "date": "2026-12-30",
        "method": (
            "Continuous frames 100-219 (120 frames, 4.0 s at 30 FPS) of each of the four "
            "recordings, same six road-user target classes, confidence 0.25, mid-height "
            "horizontal counting line (in_side=1). Same source interval for both backends. "
            "No identity ground truth exists, so ID-switch, fragmentation rate and tracking "
            "accuracy are not reported. Short tracks (hits 2-4) and tentative-removal counts "
            "are reported as observed noise proxies only."
        ),
        "tracking_defaults": {
            "track_high_thresh": 0.5,
            "track_low_thresh": 0.1,
            "new_track_thresh": 0.35,
            "track_buffer": 30,
            "match_thresh": 0.8,
        },
        "threshold_investigation_frames_130_149": {
            "rf_detr": threshold_summary(thr_rf),
            "rtdetr": threshold_summary(thr_rt),
            "finding": (
                "On April 26 frames 130-149 every box from both models scores 0.25-0.31, so "
                "both return zero detections at 0.50 and similar counts at 0.25. RT-DETRv2's "
                "earlier zero count was its 0.50 default threshold, not a video defect. "
                "With new_track_thresh=0.35 the highest score (0.31) still does not start a "
                "track on this clip; the Accuracy preset (0.30) does."
            ),
        },
        "threshold_tradeoff_rf": {
            "source": "_configs_rf.json",
            "note": configs["note"],
            "results": config_rows,
            "adopted": (
                "new_track_thresh=0.35: April 23 tracks 23 (0 short, 5 mid, 18 long, 8 "
                "tentative removed); April 26 tracks 8 (1 short, 2 mid, 1 long; 0 tentative "
                "removed). 0.30 adds tracks but removes 22 tentative tracks on April 23; 0.25 "
                "removes 276 tentative tracks and creates 5 short tracks. 0.35 was chosen "
                "for this balance, not to maximize track counts."
            ),
        },
        "continuous_clips": {"rf_detr": rf_track, "rtdetr": rt_track},
        "comparison": comparison,
        "observed_behaviour": [
            "April 23 is the richest clip: RF-DETR 23 confirmed tracks with 18 tracks of "
            "30+ hits and no 2-4 hit tracks; RT-DETRv2 82 confirmed tracks with 10 short "
            "(2-4 hit) tracks, 30 discarded tentative tracks and 24 duplicate boxes removed.",
            "April 21 and April 24 with RF-DETR have few high-score detections (3 each) and "
            "mostly low-band detections (95 and 356). With the new start threshold they "
            "produce 3 confirmed tracks each, all with 5+ hits (April 21: 3 tracks of 5-29 "
            "hits; April 24: 2 of 5-29, 1 of 30+).",
            "April 26 RF-DETR produces 8 tracks from 67 high and 154 low detections; 7 are "
            "lost during the clip and 1 is re-found, 5 duplicate boxes removed, 1 short "
            "track. This is more fragmented than the high-score-only April 23 scene and "
            "reflects the low confidence of distant vehicles in that recording.",
            "RT-DETRv2 returns about 2.4-3.1x more detections than RF-DETR on the same "
            "frames (April 23: 6593 vs 2634; April 26: 418 vs 221) and more tracks on every "
            "clip. More boxes is not evidence of higher accuracy; it also produces more "
            "tentative and short tracks in the busy clip.",
            "Track IDs are not compared with independent identity labels. No ID-switch rate "
            "or fragmentation rate is claimed.",
        ],
        "diagnostics_fields": [
            "frames",
            "detections_total",
            "detections_high",
            "detections_low",
            "detections_below_low",
            "detections_invalid",
            "tracks_created",
            "tracks_activated",
            "tracks_confirmed",
            "tracks_lost",
            "tracks_refound",
            "tracks_removed",
            "tentative_removed",
            "duplicates_removed",
            "tracks_hits_2_4",
            "tracks_hits_5_29",
            "tracks_hits_30_plus",
            "max_track_hits",
            "mean_track_hits",
        ],
        "regression_tests": {
            "file": "tests/test_tracking_reliability.py",
            "count": 17,
            "cases": [
                "detection above high threshold starts and confirms a track",
                "detection in low-high band extends an existing track and cannot start with new_track_thresh=0.5",
                "detection below low threshold is ignored",
                "detection exactly at low threshold enters the low band",
                "detection near new_track_thresh boundary (inside/outside)",
                "empty detection frames lose the track",
                "temporary missing detection and re-found same ID",
                "reappearance after the buffer gets a new ID",
                "different classes keep separate tracks and class voting flips label",
                "invalid bounding boxes are skipped and counted",
                "one-frame clip activates on the first frame",
                "two-frame clip confirms one track",
                "chunked session stepping and diagnostics",
                "stop preserves partial output and marks interrupted",
                "abort removes partial output",
                "stop before first frame gives zero frames and interrupted",
                "dashboard job helpers (create, stop, finish, discard, duration)",
            ],
        },
        "limitations": [
            "No identity ground truth: observed behaviour only.",
            "Default new_track_thresh=0.35 still yields 0 tracks on April 26 frames 130-149 "
            "(max confidence 0.31); Accuracy preset (0.30) is needed there.",
            "ByteTrack association is IoU-only and class-agnostic; there is no re-identification.",
            "April 21 is mostly browser UI footage; road-user detection there is sparse.",
        ],
    }
    (OUT_DIR / "tracking_reliability_results.json").write_text(
        json.dumps(tracking_payload, indent=2, default=str), encoding="utf-8"
    )

    tracking_perf = {}
    for backend, data in (("rf_detr", rf_track), ("rtdetr", rt_track)):
        per_video = {}
        for video, item in data["per_video"].items():
            per_video[video] = {
                "frames_processed": item["frames_processed"],
                "average_inference_ms": item["average_inference_ms"],
                "processing_fps": item["processing_fps"],
            }
        avg_ms = sum(v["average_inference_ms"] for v in per_video.values()) / len(per_video)
        avg_fps = sum(v["processing_fps"] for v in per_video.values()) / len(per_video)
        tracking_perf[backend] = {
            "peak_rss_mb": data["peak_rss_mb"],
            "mean_inference_latency_ms": round(avg_ms, 2),
            "mean_processing_fps": round(avg_fps, 3),
            "per_video": per_video,
        }

    presets = {}
    for name, preset in PRESETS.items():
        presets[name] = {
            "confidence_threshold": preset.confidence_threshold,
            "track_high_thresh": preset.track_high_thresh,
            "track_low_thresh": preset.track_low_thresh,
            "new_track_thresh": preset.new_track_thresh,
            "track_buffer": preset.track_buffer,
        }

    performance_payload = {
        "date": "2026-12-30",
        "hardware": perf_bench["hardware"],
        "method": (
            "Detection benchmark: 100 frames (25 evenly spaced frames per recording, "
            "1280x720), confidence 0.25 for both models, same six road-user classes, CPU-only. "
            "Tracking pipeline: continuous 120-frame clips (source frames 100-219) of all four "
            "recordings with the final tracker defaults (new_track_thresh=0.35). No ground "
            "truth exists; no precision, recall or mAP is reported."
        ),
        "detection_benchmark": {
            "source": "evaluation/ultimate_release_candidate/detector_benchmark.json",
            "rf_detr": {
                "total_detections": det_bench["rf_detr"]["total_detections"],
                "empty_frames": det_bench["rf_detr"]["empty_frames"],
                "class_totals": det_bench["rf_detr"]["class_totals"],
                "confidence_mean": det_bench["rf_detr"]["confidence_mean"],
                "latency_ms": det_bench["rf_detr"]["latency_ms"],
                "effective_fps": det_bench["rf_detr"]["effective_fps"],
                "model_load_ms": det_bench["rf_detr"]["model_load_ms"],
                "peak_rss_mb": det_bench["rf_detr"]["peak_rss_mb"],
                "per_video": det_bench["rf_detr"]["per_video"],
            },
            "rtdetr": {
                "total_detections": det_bench["rtdetr"]["total_detections"],
                "empty_frames": det_bench["rtdetr"]["empty_frames"],
                "class_totals": det_bench["rtdetr"]["class_totals"],
                "confidence_mean": det_bench["rtdetr"]["confidence_mean"],
                "latency_ms": det_bench["rtdetr"]["latency_ms"],
                "effective_fps": det_bench["rtdetr"]["effective_fps"],
                "model_load_ms": det_bench["rtdetr"]["model_load_ms"],
                "peak_rss_mb": det_bench["rtdetr"]["peak_rss_mb"],
                "per_video": det_bench["rtdetr"]["per_video"],
            },
            "comparison": det_bench["comparison"],
            "observations": det_bench["observations"],
        },
        "tracking_pipeline_120_frames": tracking_perf,
        "why_rtdetr_returns_more_detections": (
            "RT-DETRv2 returned more than twice as many high-score boxes as RF-DETR on the "
            "same frames (2130 vs 946 detections; 0 vs 14 empty frames), mainly more person, "
            "truck and bus labels, including crowded and browser-UI frames. This is a raw "
            "output-count difference without ground truth; more boxes do not show better "
            "accuracy. RT-DETRv2 is also about 2.3x slower per frame (1012 ms vs 440 ms)."
        ),
        "dashboard_browser_interaction": {
            "note": (
                "Measured during the browser verification session while a separate RT-DETRv2 "
                "tracking benchmark process was using the same CPU. These numbers show the "
                "dashboard controls working; they are not clean performance measurements."
            ),
            "stopped_job": {
                "video": "2024-04-23 10-31-54.mp4",
                "start_frame": 100,
                "max_frames": 60,
                "stop_clicked_at_frames": 33,
                "stopped_after_frames": 37,
                "total_detections": 722,
                "unique_tracks": 15,
                "processing_seconds": 39.42,
                "processing_fps": 0.94,
                "partial_output_preserved": True,
            },
            "completed_job": {
                "start_frame": 100,
                "max_frames": 4,
                "frames_processed": 4,
                "total_detections": 89,
                "unique_tracks": 15,
                "processing_seconds": 1.61,
                "processing_fps": 2.49,
            },
        },
        "webcam": webcam,
        "presets": presets,
        "notes": [
            "RF-DETR Nano is about 2.3 FPS on detection and about 1.7-2.2 FPS in the full "
            "tracking pipeline at 1280x720 on this CPU; RT-DETRv2 is about 1.0 FPS on "
            "detection and about 0.9-1.0 FPS in the tracking pipeline.",
            "Peak RSS stayed below 1 GB in all runs (detection benchmark peak 798.4 MB "
            "RF-DETR, 553.1 MB RT-DETRv2; tracking clips 529.1 MB and 513.1 MB).",
            "Model loading: about 14.2 s RF-DETR and 9.9 s RT-DETRv2 cold; cached after first load.",
            "The system is not real-time. Use start frame and maximum frames for long recordings.",
            "Presets change confidence and tracking thresholds only; no preset changes the "
            "model, input resolution or class coverage.",
        ],
    }
    (OUT_DIR / "performance_results.json").write_text(
        json.dumps(performance_payload, indent=2, default=str), encoding="utf-8"
    )

    crossing_file = OUT_DIR / "crossing_investigation.json"
    by_class_file = OUT_DIR / "crossing_investigation_allclasses.json"
    crossing = load("crossing_investigation.json") if crossing_file.exists() else None
    by_class = load("crossing_investigation_allclasses.json") if by_class_file.exists() else None

    def event_rows(data: dict | None) -> list[dict]:
        if not data:
            return []
        rows = []
        for entry in data["events"]:
            event = entry["event"]
            rows.append(
                {
                    "event_id": event["event_id"],
                    "track_id": event["track_id"],
                    "label": event["label"],
                    "direction": event["direction"],
                    "source_frame": event["source_frame"],
                    "timestamp_seconds": event["timestamp_seconds"],
                    "frame_gap": event["frame_gap"],
                    "from": event["from"],
                    "to": event["to"],
                    "vertical_movement_px": round(event["to"][1] - event["from"][1], 2),
                    "confidence": event["confidence"],
                    "track_hits": event["track_hits"],
                    "line": event["line"],
                    "dead_zone": event["dead_zone"],
                }
            )
        return rows

    clip_crossings = {
        backend: {video: item["total_crossings"] for video, item in data["per_video"].items()}
        for backend, data in (("rf_detr", rf_track), ("rtdetr", rt_track))
    }
    counting_payload = {
        "date": "2026-12-30",
        "counting_line_semantics": {
            "intersection": "finite line segment; crossing outside the drawn segment is ignored",
            "dead_zone_px": 5.0,
            "in_side": 1,
            "direction": "top to bottom = IN, bottom to top = OUT (default; in_side=-1 flips)",
            "duplicate_prevention": "per-track last side and last outside-dead-zone centre; movement back and forth counts each real crossing",
            "per_class": True,
            "total": True,
            "event_fields": [
                "event_id",
                "video",
                "track_id",
                "label",
                "direction",
                "from (last outside-dead-zone centre used for intersection)",
                "to",
                "frame (counter frame)",
                "source_frame",
                "previous_frame",
                "frame_gap",
                "timestamp_seconds",
                "confidence",
                "track_hits",
                "line",
                "dead_zone",
            ],
        },
        "multiple_lines": {
            "api": "ObjectCounter(lines=[CountingLine(...), CountingLine(...)])",
            "per_line_outputs": [
                "per_line_counts",
                "countings_by_line",
                "events include the line name",
                "to_dict() includes per_line_counts and counting_lines",
                "CSV export includes line:<name>:in and line:<name>:out columns",
            ],
            "dashboard": (
                "The dashboard configures one counting line with a supported CountingLine "
                "API; multiple lines are available to library callers and scripts."
            ),
            "tests": "tests/test_counting_reliability.py (10 tests)",
        },
        "april26_investigation": {
            "file": "crossing_investigation.json",
            "road_user_classes": {
                "target_classes": ["person", "car", "truck", "bus", "motorcycle", "bicycle"],
                "frames_processed": crossing["frames_processed"] if crossing else None,
                "total_crossings": crossing["total_crossings"] if crossing else None,
                "in_count": crossing["in_count"] if crossing else None,
                "out_count": crossing["out_count"] if crossing else None,
                "processing_fps": crossing["processing_fps"] if crossing else None,
                "events": event_rows(crossing),
            },
            "all_classes": {
                "note": (
                    "Same frames with target_classes=() (engine default when VT_TARGET_CLASSES "
                    "is not set). The dashboard always applies the road-user class filter by "
                    "default, so these non-road tracks are not counted in normal dashboard use."
                ),
                "total_crossings": by_class["total_crossings"] if by_class else None,
                "in_count": by_class["in_count"] if by_class else None,
                "out_count": by_class["out_count"] if by_class else None,
                "events": event_rows(by_class),
            },
            "evidence": "crossing_frames/ (previous milestone crops) and crossing_investigation*.json",
            "conclusion": (
                "With the final tracker defaults (new_track_thresh=0.35) and the dashboard's "
                "six road-user classes, April 26 frames 0-519 produce 0 crossings. The single "
                "car OUT event (track 9, source frame 455) from the previous milestone was not "
                "reproduced under the final tracker; it was a borderline 11.8 px shift over "
                "41 frames next to the line and is not a confirmed crossing. When the class "
                "filter is disabled, the same frames produce six rapid IN/OUT events for one "
                "non-road 'tv' track (18-26 px moves in 1-3 frames back and forth across the "
                "line): classic bounding-box jitter around a line. The dashboard's default "
                "road-user filter excludes that track; library/script callers must set "
                "VT_TARGET_CLASSES or target_classes to get the same behaviour. "
                "Conclusion: the counting geometry and direction logic are verified by "
                "synthetic tests and the event log; no real-world crossing is confirmed in "
                "this April 26 segment."
            ),
        },
        "clip_crossings_frames_100_219": clip_crossings,
        "synthetic_and_regression_tests": {
            "collected": 34,
            "files": [
                "tests/test_synthetic_counting.py",
                "tests/test_counting_edges.py",
                "tests/test_counting_reliability.py",
            ],
            "new_cases_in_counting_reliability": [
                "horizontal, vertical and diagonal finite segment crossings",
                "direction with in_side=-1 flips IN and OUT",
                "borderline dead-zone behaviour (inside dead zone does not count, leaving counts once)",
                "frame-gap handling with interrupted trajectories",
                "duplicate prevention for repeated frames and same track",
                "track history bounded and preserved",
                "multiple lines with per-line and per-class counts",
                "events contain line name, frame, timestamp, track, class and direction",
                "CSV and dict exports include per-line data",
                "reset clears per-line state",
            ],
            "previous_cases": "25 collected in test_synthetic_counting.py + test_counting_edges.py; 4 vertical/diagonal tests in test_release_candidate.py",
        },
        "exports": {
            "summary_json_fields": [
                "per_line_counts",
                "crossing_events",
                "directional_counts",
                "in_count",
                "out_count",
                "tracking_diagnostics",
                "empty_detection_frames",
                "started_from_frame",
                "interrupted",
            ],
            "crossing_csv_columns": [
                "event_id",
                "video",
                "source_frame",
                "timestamp_seconds",
                "track_id",
                "label",
                "direction",
                "confidence",
                "from_x",
                "from_y",
                "to_x",
                "to_y",
                "line_x1",
                "line_y1",
                "line_x2",
                "line_y2",
            ],
            "verified_by": [
                "test_counting_reliability.py export test",
                "test_dashboard.py summarize/CSV tests",
                "browser download buttons present after stop and completion",
            ],
        },
        "real_world_accuracy": "Not validated. No independent crossing labels exist.",
    }
    (OUT_DIR / "counting_regression_results.json").write_text(
        json.dumps(counting_payload, indent=2, default=str), encoding="utf-8"
    )

    print(
        "wrote tracking_reliability_results.json, performance_results.json, counting_regression_results.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
