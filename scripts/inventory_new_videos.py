"""Inventory the four newly downloaded evaluation videos.

Writes SHA-256, ffprobe metadata, OpenCV decode check, and a machine-readable
JSON + Markdown report under evaluation/real_world_production/dataset_inventory/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT / "data" / "evaluation videos"
OUT_DIR = PROJECT / "evaluation" / "real_world_production" / "dataset_inventory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_NAMES = [
    "2024-04-30 15-59-50.mp4",
    "2024-04-30 17-17-27.mp4",
    "2024-05-07 18-24-33.mp4",
    "2024-09-09 15-17-01.mp4",
]

FFPROBE = shutil.which("ffprobe") or shutil.which("ffprobe.exe") or "ffprobe"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ffprobe_metadata(path: Path) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if out.returncode != 0:
        return {"error": out.stderr.strip() or "ffprobe failed"}
    data = json.loads(out.stdout)
    video_stream = None
    audio_streams = []
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and video_stream is None:
            video_stream = s
        elif s.get("codec_type") == "audio":
            audio_streams.append(s)
    fmt = data.get("format", {})
    r_frame_rate = video_stream.get("r_frame_rate") if video_stream else None
    avg_frame_rate = video_stream.get("avg_frame_rate") if video_stream else None
    # parse fractions
    def parse_frac(s):
        if not s or "/" not in s:
            return None
        a, b = s.split("/")
        try:
            return float(a) / float(b) if float(b) != 0 else None
        except Exception:
            return None
    return {
        "format_name": fmt.get("format_name"),
        "format_long_name": fmt.get("format_long_name"),
        "duration_seconds": float(fmt.get("duration")) if fmt.get("duration") else None,
        "size_bytes": int(fmt.get("size")) if fmt.get("size") else None,
        "bit_rate": int(fmt.get("bit_rate")) if fmt.get("bit_rate") else None,
        "video_codec": video_stream.get("codec_name") if video_stream else None,
        "video_codec_long": video_stream.get("codec_long_name") if video_stream else None,
        "profile": video_stream.get("profile") if video_stream else None,
        "pix_fmt": video_stream.get("pix_fmt") if video_stream else None,
        "width": int(video_stream.get("width")) if video_stream and video_stream.get("width") else None,
        "height": int(video_stream.get("height")) if video_stream and video_stream.get("height") else None,
        "r_frame_rate": r_frame_rate,
        "r_frame_rate_value": parse_frac(r_frame_rate),
        "avg_frame_rate": avg_frame_rate,
        "avg_frame_rate_value": parse_frac(avg_frame_rate),
        "nb_frames": int(video_stream.get("nb_frames")) if video_stream and video_stream.get("nb_frames") else None,
        "duration_stream": float(video_stream.get("duration")) if video_stream and video_stream.get("duration") else None,
        "audio_streams": len(audio_streams),
        "audio_codecs": [a.get("codec_name") for a in audio_streams],
        "variable_frame_rate": (r_frame_rate != avg_frame_rate),
    }


def opencv_decode_check(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    decoded = 0
    first_ok = False
    last_ok = False
    corrupted = False
    if opened:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            decoded += 1
            if idx == 0:
                first_ok = True
            last_ok = True
            idx += 1
        # detect decode error by trying to read one more
    cap.release()
    fully = (decoded == reported) if reported > 0 else (decoded > 0)
    if reported > 0 and decoded != reported:
        corrupted = True
    return {
        "opencv_opened": opened,
        "width": width,
        "height": height,
        "fps": round(fps, 6),
        "reported_frames": reported,
        "decoded_frames": decoded,
        "fully_decoded": fully,
        "corrupted_or_short": corrupted,
        "first_frame_ok": first_ok,
        "last_frame_ok": last_ok,
    }


def main() -> None:
    rows = []
    for name in VIDEO_NAMES:
        path = SRC_DIR / name
        print(f"=== {name} ===")
        if not path.is_file():
            print("MISSING")
            continue
        size = path.stat().st_size
        digest = sha256_file(path)
        print("sha256", digest)
        meta = ffprobe_metadata(path)
        dec = opencv_decode_check(path)
        print("decode", dec)
        row = {
            "filename": name,
            "file_size_bytes": size,
            "sha256": digest,
            "source": "user downloaded (four new evaluation recordings)",
            **{f"ffprobe_{k}": v for k, v in meta.items()},
            **{f"opencv_{k}": v for k, v in dec.items()},
            "processing_status": "not yet processed",
            "evaluation_status": "pending",
            "annotation_status": "unannotated",
        }
        rows.append(row)

    # JSON
    json_path = OUT_DIR / "video_inventory.json"
    json_path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    print("wrote", json_path)

    # CSV (flattened, selected columns)
    csv_cols = [
        "filename", "file_size_bytes", "sha256", "ffprobe_video_codec", "ffprobe_width",
        "ffprobe_height", "ffprobe_r_frame_rate_value", "ffprobe_avg_frame_rate_value",
        "ffprobe_nb_frames", "ffprobe_duration_seconds", "ffprobe_audio_streams",
        "opencv_reported_frames", "opencv_decoded_frames", "opencv_fully_decoded",
        "opencv_corrupted_or_short", "processing_status", "evaluation_status",
        "annotation_status",
    ]
    csv_path = OUT_DIR / "video_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in csv_cols})
    print("wrote", csv_path)

    # Markdown
    md_path = OUT_DIR / "video_inventory_report.md"
    lines = ["# Video Inventory Report — New Evaluation Dataset", "", "Four newly downloaded recordings.", ""]
    for r in rows:
        lines.append(f"## {r['filename']}")
        lines.append("")
        lines.append(f"- **file_size_bytes**: {r['file_size_bytes']}")
        lines.append(f"- **sha256**: `{r['sha256']}`")
        lines.append(f"- **codec**: {r['ffprobe_video_codec']} ({r['ffprobe_video_codec_long']})")
        lines.append(f"- **resolution**: {r['ffprobe_width']}x{r['ffprobe_height']}")
        lines.append(f"- **r_frame_rate**: {r['ffprobe_r_frame_rate']} ({r['ffprobe_r_frame_rate_value']})")
        lines.append(f"- **avg_frame_rate**: {r['ffprobe_avg_frame_rate']} ({r['ffprobe_avg_frame_rate_value']})")
        lines.append(f"- **variable_frame_rate**: {r['ffprobe_variable_frame_rate']}")
        lines.append(f"- **nb_frames (ffprobe)**: {r['ffprobe_nb_frames']}")
        lines.append(f"- **duration (ffprobe)**: {r['ffprobe_duration_seconds']}")
        lines.append(f"- **audio_streams**: {r['ffprobe_audio_streams']} ({r['ffprobe_audio_codecs']})")
        lines.append(f"- **pix_fmt**: {r['ffprobe_pix_fmt']}")
        lines.append(f"- **profile**: {r['ffprobe_profile']}")
        lines.append(f"- **opencv reported frames**: {r['opencv_reported_frames']}")
        lines.append(f"- **opencv decoded frames**: {r['opencv_decoded_frames']}")
        lines.append(f"- **fully decoded**: {r['opencv_fully_decoded']}")
        lines.append(f"- **corrupted/short**: {r['opencv_corrupted_or_short']}")
        lines.append(f"- **first/last frame ok**: {r['opencv_first_frame_ok']} / {r['opencv_last_frame_ok']}")
        lines.append(f"- **processing_status**: {r['processing_status']}")
        lines.append(f"- **evaluation_status**: {r['evaluation_status']}")
        lines.append(f"- **annotation_status**: {r['annotation_status']}")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", md_path)


if __name__ == "__main__":
    main()
