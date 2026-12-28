"""Explicitly download the configured RF-DETR Nano checkpoint.

VisionTrack AI never downloads weights during startup, detection, or tests.
Run this script once to fetch the official RF-DETR Nano checkpoint into the
configured models directory.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --model rf-detr-nano.pth
    python scripts/download_model.py --force

This script needs network access and downloads the checkpoint from Roboflow's
official RF-DETR model repository. The RF-DETR Nano model is Apache-2.0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings, load_settings  # noqa: E402
from src.exceptions import VisionTrackError  # noqa: E402


def resolve_target(settings: Settings, model: str | None) -> Path:
    """Return the checkpoint path for an optional model name or path argument."""
    if not model:
        return settings.model_path
    candidate = Path(model).expanduser()
    if candidate.is_absolute() or candidate.parent != Path("."):
        return candidate.resolve()
    return settings.models_dir / candidate


def download_model(model_path: Path, *, force: bool = False) -> Path:
    """Download the checkpoint to ``model_path`` if missing. Return the final path."""
    if model_path.is_file() and not force:
        print(f"Model already exists: {model_path}")
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    from rfdetr.assets.model_weights import download_pretrain_weights

    download_pretrain_weights(str(model_path), redownload=force)
    if not model_path.is_file():
        raise RuntimeError(f"Download finished but no checkpoint was found at {model_path}")
    print(f"Model saved to: {model_path}")
    return model_path


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        description="Download the RF-DETR Nano checkpoint into the configured models directory."
    )
    parser.add_argument(
        "--model",
        help="Checkpoint name (for example rf-detr-nano.pth) or path. Defaults to VT_MODEL_NAME.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even when the checkpoint file already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the download helper and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        target = resolve_target(settings, args.model)
        download_model(target, force=args.force)
    except (VisionTrackError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # RF-DETR can raise its own error types.
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
