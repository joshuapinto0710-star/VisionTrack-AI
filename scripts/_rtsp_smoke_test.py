import shutil
import subprocess, time, sys, os
from pathlib import Path

root = Path(__file__).resolve().parent.parent
mediamtx = root / "tools" / "mediamtx" / "mediamtx.exe"
ffmpeg = Path(shutil.which("ffmpeg") or "ffmpeg")
video = root / "data" / "evaluation videos" / "2024-04-30 15-59-50.mp4"
url = "rtsp://127.0.0.1:8554/traffic"

# Start mediamtx
mt = subprocess.Popen([str(mediamtx)], cwd=str(mediamtx.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)

# Start ffmpeg publish (loop)
ff = subprocess.Popen([
    str(ffmpeg), "-re", "-stream_loop", "-1", "-i", str(video),
    "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp", url,
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(3)

import cv2
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("opened:", cap.isOpened())
frames = 0
for _ in range(10):
    ok, f = cap.read()
    if ok and f is not None:
        frames += 1
    time.sleep(0.1)
print("frames read:", frames)
cap.release()
ff.terminate()
mt.terminate()
print("done")
