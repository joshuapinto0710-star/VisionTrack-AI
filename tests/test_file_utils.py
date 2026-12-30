"""Tests for directory initialization, path handling, and safe file output."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings
from src.exceptions import FileHandlingError, ValidationError
from src.file_utils import (
    ensure_directories,
    is_within,
    resolve_path,
    safe_output_path,
    validate_input_file,
)


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        outputs_dir=tmp_path / "outputs",
        evaluation_dir=tmp_path / "evaluation",
        models_dir=tmp_path / "models",
    )


def test_ensure_directories_creates_all(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    created = ensure_directories(settings)

    for directory in created:
        assert directory.is_dir()
    assert (tmp_path / "outputs" / "logs").is_dir()
    assert (tmp_path / "outputs" / "images").is_dir()
    assert (tmp_path / "data").is_dir()


def test_ensure_directories_is_idempotent(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ensure_directories(settings)
    ensure_directories(settings)
    assert (tmp_path / "outputs").is_dir()


def test_ensure_directories_wraps_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path)

    def fail_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("denied")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    with pytest.raises(FileHandlingError):
        ensure_directories(settings)


def test_resolve_path_relative_and_absolute(tmp_path: Path) -> None:
    assert resolve_path("file.txt", tmp_path) == (tmp_path / "file.txt").resolve()
    absolute = tmp_path / "abs" / "file.txt"
    assert resolve_path(absolute, tmp_path) == absolute.resolve()


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_resolve_path_rejects_empty(bad: str | None) -> None:
    with pytest.raises(ValidationError):
        resolve_path(bad)  # type: ignore[arg-type]


def test_is_within(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    inside = root / "a" / "b.txt"
    outside = tmp_path / "other.txt"
    assert is_within(inside, root)
    assert is_within(root, root)
    assert not is_within(outside, root)


def test_windows_style_paths_are_supported(tmp_path: Path) -> None:
    nested = safe_output_path(tmp_path, "images", "frame_0001.png")
    assert nested.exists() is False
    assert nested.parent.is_dir()
    assert nested == tmp_path / "images" / "frame_0001.png"


def test_safe_output_path_creates_parent(tmp_path: Path) -> None:
    result = safe_output_path(tmp_path, "reports", "summary.json")
    assert result.parent.is_dir()
    assert result.parent.parent == tmp_path.resolve()


@pytest.mark.parametrize(
    "parts",
    [
        (),
        ("",),
        ("   ",),
        ("..", "escape.txt"),
        ("nested", "..", "..", "escape.txt"),
        ("/absolute.txt",),
        ("C:\\Windows\\system32\\evil.txt",),
    ],
)
def test_safe_output_path_rejects_unsafe_parts(tmp_path: Path, parts: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        safe_output_path(tmp_path, *parts)


@pytest.mark.parametrize(
    "part",
    [
        # POSIX absolute paths.
        "/etc/passwd",
        "/tmp/evil.txt",
        # Windows drive-letter paths (both separators).
        "C:\\Windows\\system32\\evil.txt",
        "C:/Windows/system32/evil.txt",
        "c:evil.txt",
        # Windows UNC and device paths.
        "\\\\server\\share\\evil.txt",
        "//server/share/evil.txt",
        "\\?\\C:\\evil.txt",
        # Traversal and multi-component paths.
        "..",
        ".",
        "../escape.txt",
        "nested/file.txt",
        "nested\\file.txt",
        "~/.ssh/id_rsa",
        "bad\x00name.txt",
    ],
)
def test_safe_output_path_rejects_platform_independent_unsafe_parts(
    tmp_path: Path, part: str
) -> None:
    with pytest.raises(ValidationError):
        safe_output_path(tmp_path, part)


@pytest.mark.parametrize(
    "parts",
    [
        ("frame_0001.png",),
        ("images", "frame_0001.png"),
        ("reports", "summary.json"),
        ("my file (1).jpg",),
    ],
)
def test_safe_output_path_accepts_legitimate_relative_parts(
    tmp_path: Path, parts: tuple[str, ...]
) -> None:
    result = safe_output_path(tmp_path, *parts)
    assert result == tmp_path.resolve().joinpath(*parts)
    assert result.parent.is_dir()


def test_safe_output_path_wraps_os_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("denied")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    with pytest.raises(FileHandlingError):
        safe_output_path(tmp_path, "images", "out.png")


def test_validate_input_file_accepts_valid_file(tmp_path: Path) -> None:
    image = tmp_path / "sample.PNG"
    image.write_bytes(b"data")
    assert validate_input_file(image, (".png", ".jpg"), "image") == image.resolve()


def test_validate_input_file_is_case_insensitive(tmp_path: Path) -> None:
    image = tmp_path / "sample.JPG"
    image.write_bytes(b"data")
    assert validate_input_file(image, (".jpg",), "image").name == "sample.JPG"


def test_validate_input_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        validate_input_file("", (".png",), "image")
    with pytest.raises(ValidationError):
        validate_input_file(tmp_path / "missing.png", (".png",), "image")
    with pytest.raises(ValidationError):
        validate_input_file(tmp_path, (".png",), "image")

    wrong_format = tmp_path / "notes.txt"
    wrong_format.write_text("hello", encoding="utf-8")
    with pytest.raises(ValidationError):
        validate_input_file(wrong_format, (".png",), "image")

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValidationError):
        validate_input_file(empty, (".png",), "image")


def test_validate_input_file_wraps_stat_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "sample.png"
    path.write_bytes(b"data")

    def fail_stat(self: Path, *args: object, **kwargs: object) -> object:
        raise OSError("stat failed")

    monkeypatch.setattr(Path, "stat", fail_stat)
    with pytest.raises(FileHandlingError):
        validate_input_file(path, (".png",), "image")
