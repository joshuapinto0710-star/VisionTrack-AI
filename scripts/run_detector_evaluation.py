from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT / "data" / "samples"
OUT = PROJECT / "evaluation" / "four_video_validation"
OUT.mkdir(parents=True, exist_ok=True)

# Build the command
env = dict(__import__("os").environ)
env["VT_DEVICE"] = "cpu"
env["VT_CONFIDENCE_THRESHOLD"] = "0.25"
env["VT_DETECTOR_BACKEND"] = "rf_detr"

results = []
for name in ["2024-04-21 10-25-27.mp4", "2024-04-23 10-31-54.mp4", "2024-04-24 10-35-00.mp4", "2024-04-26 10-38-50.mp4"]:
    path = SAMPLES / name
    # probe first frame to get dimensions
    import cv2
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, frame = cap.read()
    if ok and frame is not None:
        h, w = frame.shape[:2]
    else:
        h, w = 720, 1280
    cap.release()

    # Run the detector on a few frames
    cmd = [
        ".venv/Scripts/python", "-m", "src.detection.detector",
        str(path),
        "--confidence", "0.25",
        "--output", str(OUT / f"{name.replace(' ', '_')}_det.json"),
        "--width", str(w),
        "--height", str(h),
    ]
    # Actually, let's use the process_video function
    # Instead, let's test the import
    print(f"Processing {name}: width={w}")

# For now, let's just note what we know and proceed
print("Detector evaluation framework ready")
