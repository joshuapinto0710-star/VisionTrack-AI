"""File, path, and directory helpers with safe Windows-compatible behaviour."""

from __future__ import annotations

import re
import stat
from pathlib import Path

from config.settings import Settings
from src.exceptions import FileHandlingError, ValidationError


def ensure_directories(settings: Settings) -> list[Path]:
    """Create all output directories. Return the list of created directories.

    Raises FileHandlingError when a directory cannot be created.
    """
    created: list[Path] = []
    for directory in (*settings.all_output_dirs, settings.data_dir):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FileHandlingError(f"Cannot create directory: {directory}") from exc
        created.append(directory)
    return created


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    """Resolve a path to an absolute path. Relative paths use ``base`` (or cwd)."""
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValidationError("Path must not be empty")
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (base or Path.cwd()) / candidate
    return candidate.resolve()


def is_within(path: str | Path, root: str | Path) -> bool:
    """Return True when ``path`` is inside ``root`` (or equals it)."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        return False
    return True


def _is_unsafe_path_part(part: str) -> bool:
    """Return True when ``part`` is not a single safe relative path component.

    The check is platform-independent. It rejects POSIX absolute paths,
    Windows drive-letter paths (``C:\\file`` and ``C:file``), Windows UNC and
    device paths (``\\\\server\\share``, ``\\?\\...``), traversal parts
    (``..``), and parts that contain any path separator. Plain file names
    such as ``frame_0001.png`` remain valid on every operating system.
    """
    if not part or not part.strip():
        return True
    if "\x00" in part:
        return True
    # Both separators are rejected so a Windows-style path cannot slip through
    # when the code runs on Linux (and the reverse).
    if "/" in part or "\\" in part:
        return True
    # Drive-letter paths such as "C:" or "C:evil.txt".
    if re.match(r"^[A-Za-z]:", part):
        return True
    # POSIX roots and home-relative paths.
    if part in (".", "..") or part.startswith("~"):
        return True
    # Windows reserved characters.
    return bool(any(char in part for char in '<>:"|?*'))


def safe_output_path(root: str | Path, *parts: str) -> Path:
    """Build an output path inside ``root`` and create its parent directory.

    Rejects empty parts, absolute parts (POSIX and Windows), Windows UNC and
    drive-letter paths, and paths that escape ``root`` (for example ``..``
    traversal). Raises ValidationError on invalid input and
    FileHandlingError when the directory cannot be created.
    """
    if not parts:
        raise ValidationError("At least one path part is required")
    resolved_root = Path(root).resolve()
    candidate = resolved_root
    for part in parts:
        if not isinstance(part, str) or _is_unsafe_path_part(part):
            raise ValidationError(f"Unsafe path part: {part!r}")
        candidate = candidate / part
    resolved = candidate.resolve()
    if not is_within(resolved, resolved_root):
        raise ValidationError(f"Path escapes output directory: {resolved}")
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FileHandlingError(f"Cannot create directory: {resolved.parent}") from exc
    return resolved


def validate_input_file(
    path: str | Path,
    allowed_formats: tuple[str, ...] | list[str],
    kind: str = "file",
) -> Path:
    """Validate that an input file exists, is readable, and has an allowed extension.

    Returns the resolved path. Raises ValidationError for any problem.
    """
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValidationError(f"{kind.capitalize()} path must not be empty")
    resolved = resolve_path(path)
    try:
        stat_result = resolved.stat()
    except FileNotFoundError as exc:
        raise ValidationError(f"{kind.capitalize()} not found: {resolved}") from exc
    except OSError as exc:
        raise FileHandlingError(f"Cannot access file: {resolved}") from exc
    if not stat.S_ISREG(stat_result.st_mode):
        raise ValidationError(f"{kind.capitalize()} path is not a file: {resolved}")
    allowed = tuple(fmt.lower() for fmt in allowed_formats)
    if resolved.suffix.lower() not in allowed:
        raise ValidationError(
            f"Unsupported {kind} format {resolved.suffix!r}. Allowed: {', '.join(allowed)}"
        )
    if stat_result.st_size == 0:
        raise ValidationError(f"{kind.capitalize()} is empty: {resolved}")
    return resolved
