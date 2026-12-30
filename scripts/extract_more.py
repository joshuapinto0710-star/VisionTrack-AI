from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation" / "frames" / "v4_check"
OUT.mkdir(parents=True, exist_ok=True)

name = "2024-04-26 10-38-50.mp4"
path = SAMPLES / name
cap = cv2.VideoCapture(str(path))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
positions = [0, 1, 2, 5, 10, 20, 30, 50, 70, 90]
for pct in positions:
    p = int(total * pct / 100.0)
    p = min(max(p, 0), total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, p)
    ok, frame = cap.read()
    if ok and frame is not None:
        outp = OUT / f"pct{pct:02d}_frame_{p:06d}.jpg"
        cv2.imwrite(str(outp), frame)
        print(f"pct{pct}: frame {p} shape {frame.shape}")
cap.release()
print("done")
