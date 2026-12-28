"""Tests for the explicit RF-DETR Nano checkpoint download helper."""

from __future__ import annotations

from pathlib import Path

from config.settings import Settings
from scripts import download_model
from src.exceptions import VisionTrackError


def test_resolve_target_uses_settings_default(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, models_dir=tmp_path / "models")
    target = download_model.resolve_target(settings, None)
    assert target == settings.model_path
    assert target.name == "rf-detr-nano.pth"


def test_download_model_skips_existing_checkpoint(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "models" / "rf-detr-nano.pth"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    called = []
    monkeypatch.setattr(
        "rfdetr.assets.model_weights.download_pretrain_weights",
        lambda *args, **kwargs: called.append((args, kwargs)),
    )

    result = download_model.download_model(target)

    assert result == target
    assert called == []


def test_download_model_calls_rfdetr_downloader(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "models" / "rf-detr-nano.pth"
    called = []

    def fake_download(path: str, *, redownload: bool = False) -> None:
        called.append((path, redownload))
        Path(path).write_bytes(b"downloaded")

    monkeypatch.setattr(
        "rfdetr.assets.model_weights.download_pretrain_weights",
        fake_download,
    )

    result = download_model.download_model(target, force=True)

    assert result == target
    assert called == [(str(target), True)]
    assert target.read_bytes() == b"downloaded"


def test_download_model_reports_missing_file_after_download(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "models" / "rf-detr-nano.pth"
    monkeypatch.setattr(
        "rfdetr.assets.model_weights.download_pretrain_weights",
        lambda *args, **kwargs: None,
    )

    try:
        download_model.download_model(target)
    except RuntimeError as exc:
        assert "no checkpoint was found" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError for missing downloaded checkpoint")


def test_main_returns_error_for_invalid_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        download_model,
        "load_settings",
        lambda: (_ for _ in ()).throw(VisionTrackError("bad settings")),
    )
    assert download_model.main([]) == 1
