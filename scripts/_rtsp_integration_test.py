import shutil
import subprocess, time
from pathlib import Path
import cv2

root = Path(__file__).resolve().parent.parent
mediamtx = root / "tools" / "mediamtx" / "mediamtx.exe"
ffmpeg = Path(shutil.which("ffmpeg") or "ffmpeg")
video = root / "data" / "evaluation videos" / "2024-04-30 15-59-50.mp4"
url = "rtsp://127.0.0.1:8554/traffic"

mt = subprocess.Popen([str(mediamtx)], cwd=str(mediamtx.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)
ff = subprocess.Popen([str(ffmpeg), "-re", "-stream_loop", "-1", "-i", str(video), "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp", url],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(3)

from src.processing.rtsp import RTSPConnection
conn = RTSPConnection(url=url)
print("connect:", conn.connect(timeout_seconds=5.0), conn.last_error)
frame = conn.read_frame()
print("frame:", None if frame is None else frame.shape)

# Run RF-DETR detection on frame.
if frame is not None:
    from config.settings import load_settings
    from src.detection.detector import Detector
    s = load_settings()
    d = Detector(s)
    d.load()
    r = d.detect(frame)
    print("detections:", r.total_detections)

conn.disconnect()
ff.terminate(); mt.terminate()
print("done")
