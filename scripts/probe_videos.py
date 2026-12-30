import csv
import json
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation"
OUT.mkdir(parents=True, exist_ok=True)

videos = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

rows = []
for name in videos:
    path = SAMPLES / name
    exists = path.is_file()
    size = path.stat().st_size if exists else 0
    ext = path.suffix
    # probe
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    # decode all frames to check corruption
    decoded = 0
    corrupted = False
    first_frame_ok = False
    last_frame_ok = False
    if opened:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            decoded += 1
            if idx == 0:
                first_frame_ok = True
            last_frame_ok = True
            idx += 1
        # check if decoded < reported
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    fully_decoded = (decoded == frame_count) if frame_count > 0 else (decoded > 0)
    if decoded != frame_count and frame_count > 0:
        corrupted = True
    # codec
    codec = "unknown"
    if opened:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)) if False else None
    # try reading fourcc before release already done; re-open briefly
    cap2 = cv2.VideoCapture(str(path))
    if cap2.isOpened():
        code = int(cap2.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((code >> 8 * i) & 0xFF) for i in range(4)])
    cap2.release()

    row = {
        "filename": name,
        "full_path": str(path.resolve()),
        "extension": ext,
        "file_size_bytes": size,
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frame_count_reported": frame_count,
        "frames_actually_decoded": decoded,
        "fully_decoded": fully_decoded,
        "corrupted_or_unreadable": corrupted,
        "codec_fourcc": codec,
        "first_frame_readable": first_frame_ok,
        "last_frame_readable": last_frame_ok,
    }
    rows.append(row)
    print(json.dumps(row, indent=2))

# write CSV
csv_path = OUT / "video_inventory.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print("Wrote", csv_path)

# write report
report_path = OUT / "video_inventory_report.md"
with report_path.open("w", encoding="utf-8") as f:
    f.write("# Video Inventory Report\n\n")
    f.write("Four evaluation videos probed with OpenCV.\n\n")
    for r in rows:
        f.write(f"## {r['filename']}\n\n")
        for k, v in r.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n")
print("Wrote", report_path)
