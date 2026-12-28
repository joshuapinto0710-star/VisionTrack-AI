"""Centralized logging setup for VisionTrack AI."""

from __future__ import annotations

import logging
from pathlib import Path

from config.settings import LoggingSettings, Settings
from src.exceptions import FileHandlingError

LOGGER_NAME = "visiontrack"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the ``visiontrack`` namespace."""
    if not name:
        return logging.getLogger(LOGGER_NAME)
    if name == LOGGER_NAME or name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def setup_logging(
    settings: Settings | None = None,
    *,
    level: str | None = None,
    log_file: Path | None = None,
    log_to_file: bool | None = None,
) -> logging.Logger:
    """Configure and return the root application logger.

    Existing handlers on the application logger are replaced, so repeated
    calls never add duplicate output. Console output is always enabled.
    File output is enabled by default and writes to ``outputs/logs``.
    """
    config: LoggingSettings = settings.logging if settings is not None else LoggingSettings()
    effective_level = (level or config.level).upper()

    try:
        numeric_level = getattr(logging, effective_level)
    except AttributeError as exc:
        raise ValueError(f"Invalid log level: {effective_level!r}") from exc
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {effective_level!r}")

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(numeric_level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=config.format, datefmt=config.date_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    use_file = config.log_to_file if log_to_file is None else log_to_file
    target_file = log_file
    if target_file is None and settings is not None:
        target_file = settings.log_file
    if use_file and target_file is not None:
        try:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(target_file, encoding="utf-8")
        except OSError as exc:
            raise FileHandlingError(f"Cannot open log file: {target_file}") from exc
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def shutdown_logging() -> None:
    """Flush and remove all handlers from the application logger."""
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
