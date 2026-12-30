from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation" / "frames"
OUT.mkdir(parents=True, exist_ok=True)

videos = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
    "2024-04-26 10-38-50.mp4",
]

for name in videos:
    path = SAMPLES / name
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # positions: 5%, 20%, 40%, 60%, 80%, 95%
    positions = [int(total * p) for p in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)]
    positions = sorted(set(min(max(p, 0), total - 1) for p in positions))
    vdir = OUT / name.replace(".mp4", "").replace(" ", "_")
    vdir.mkdir(parents=True, exist_ok=True)
    for p in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, frame = cap.read()
        if ok and frame is not None:
            outp = vdir / f"frame_{p:06d}.jpg"
            cv2.imwrite(str(outp), frame)
            print(f"saved {outp}")
    cap.release()
print("done")
