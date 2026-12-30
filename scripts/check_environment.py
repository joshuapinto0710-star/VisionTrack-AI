#!/usr/bin/env python
r"""Diagnostic script: check environment for VisionTrack AI.

Reports Python version, active interpreter path, package imports,
selected detector backend, checkpoint availability and PyTorch device.
Does NOT install or modify packages.

Usage (PowerShell):
    .venv\Scripts\python.exe scripts/check_environment.py
    .venv-rtdetr\Scripts\python.exe scripts/check_environment.py
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_import(name: str) -> tuple[bool, str | None, str | None]:
    """Return (importable, version, error) for one module."""
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report the real import error
        return False, None, str(exc)
    version = getattr(module, "__version__", None)
    return True, str(version) if version is not None else "unknown", None


def main() -> int:
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Platform: {platform.platform()} ({platform.machine()})")
    print(f"CWD: {Path.cwd()}")
    selected = os.environ.get("VT_DETECTOR_BACKEND", "rf_detr")
    print(f"Detector backend: {selected}")
    print()

    base = ["torch", "streamlit", "plotly", "pandas", "cv2", "numpy"]
    rf_extra = ["torchvision", "rfdetr", "scipy"]
    required = base + (["transformers"] if selected == "rtdetr" else rf_extra)
    print("=== Application imports ===")
    missing = 0
    for name in base + rf_extra + ["transformers"]:
        ok, version, error = check_import(name)
        if ok:
            print(f"  {name}: OK ({version})")
        else:
            tag = "MISSING (required)" if name in required else "not installed (not required for " + selected + ")"
            if name in required:
                missing += 1
            print(f"  {name}: {tag} - {error}")
    print()

    print("=== Optional imports ===")
    for name in ["plotly.express", "plotly.graph_objects"]:
        ok, _version, error = check_import(name)
        print(f"  {name}: {'OK' if ok else 'MISSING - ' + str(error)}")
    print()

    print("=== PyTorch device ===")
    ok, _version, error = check_import("torch")
    if ok:
        import torch

        print(f"  CUDA available: {torch.cuda.is_available()}")
        print(f"  Threads: {torch.get_num_threads()}")
    else:
        print(f"  torch not importable: {error}")
    print()

    print("=== Model checkpoints ===")
    rf_path = PROJECT_ROOT / "models" / "rf-detr-nano.pth"
    print(
        f"  RF-DETR Nano: {'EXISTS' if rf_path.is_file() else 'MISSING'}"
        + (f" ({rf_path.stat().st_size} bytes)" if rf_path.is_file() else f" at {rf_path}")
    )
    rt_dir = PROJECT_ROOT / (
        "evaluation/real_world_annotation/results/experiment_06_rtdetrv2/model"
    )
    rt_file = rt_dir / "model.safetensors"
    print(
        f"  RT-DETRv2: {'EXISTS' if rt_file.is_file() else 'MISSING'}"
        + (f" ({rt_file.stat().st_size} bytes)" if rt_file.is_file() else f" at {rt_dir}")
    )
    print()

    if missing:
        print(f"RESULT: {missing} required module(s) missing for backend {selected}.")
        return 1
    print(f"RESULT: all required modules import for backend {selected}. Nothing was installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())