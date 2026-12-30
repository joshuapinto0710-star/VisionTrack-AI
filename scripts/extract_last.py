from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation" / "frames" / "last_check"
OUT.mkdir(parents=True, exist_ok=True)

videos = [
    "2024-04-21 10-25-27.mp4",
    "2024-04-23 10-31-54.mp4",
    "2024-04-24 10-35-00.mp4",
]
for name in videos:
    path = SAMPLES / name
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total - 2)
    ok, frame = cap.read()
    if ok and frame is not None:
        outp = OUT / (name.replace(".mp4","").replace(" ","_") + "_last.jpg")
        cv2.imwrite(str(outp), frame)
        print(f"saved {outp}")
    cap.release()
print("done")
