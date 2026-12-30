"""Start a local RTSP replay server using MediaMTX and publish a video.

Usage:
  python scripts/start_rtsp_replay.py --video "data/evaluation videos/x.mp4" --stream traffic
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEDIAMTX = PROJECT_ROOT / "tools" / "mediamtx" / "mediamtx.exe"
FFMPEG_ENV = os.environ.get("VT_FFMPEG_PATH") or os.environ.get("FFMPEG")
FFMPEG = Path(FFMPEG_ENV) if FFMPEG_ENV else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--stream", default="traffic")
    parser.add_argument("--port", type=int, default=8554)
    parser.add_argument("--loop", action="store_true", default=True)
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    if FFMPEG is None:
        found = shutil.which("ffmpeg")
        if found is None:
            raise SystemExit("ffmpeg not found. Install FFmpeg and add it to PATH, or set VT_FFMPEG_PATH.")
        ffmpeg_path = Path(found)
    else:
        ffmpeg_path = FFMPEG
        if not ffmpeg_path.exists():
            raise SystemExit(f"FFmpeg not found: {ffmpeg_path}")

    if not MEDIAMTX.exists():
        raise SystemExit(f"MediaMTX not found: {MEDIAMTX}")

    # Start MediaMTX.
    mt = subprocess.Popen([str(MEDIAMTX)], cwd=str(MEDIAMTX.parent),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    url = f"rtsp://127.0.0.1:{args.port}/{args.stream}"
    ff_args = [str(ffmpeg_path), "-re"]
    if args.loop:
        ff_args += ["-stream_loop", "-1"]
    ff_args += ["-i", str(video), "-c", "copy", "-f", "rtsp",
                "-rtsp_transport", "tcp", url]
    ff = subprocess.Popen(ff_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"RTSP replay running: {url}")
    print("Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
            if ff.poll() is not None or mt.poll() is not None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        for p in (ff, mt):
            try:
                p.terminate()
            except Exception:
                pass
        print("stopped")


if __name__ == "__main__":
    main()
