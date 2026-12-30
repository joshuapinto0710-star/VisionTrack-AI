from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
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
    n = 25
    positions = [int(total * i / n) for i in range(n)]
    browser_count = 0
    details = []
    for p in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, frame = cap.read()
        if not ok or frame is None:
            details.append((p, "FAIL", None))
            continue
        top = frame[:40, :, :]
        # std across the top band (low std -> uniform dark bar -> browser)
        std = float(top.reshape(-1, 3).std(axis=0).mean())
        meanv = float(top.reshape(-1, 3).mean())
        is_browser = (std < 18) and (meanv < 80)
        if is_browser:
            browser_count += 1
        details.append((p, "BROWSER" if is_browser else "webcam", round(std,1), round(meanv,1)))
    cap.release()
    print(f"\n=== {name} (total {total}) ===")
    print(f"browser-like sampled frames: {browser_count}/{n}")
    for d in details:
        print(d)
