"""Tests for centralized logging initialization."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from config.settings import LoggingSettings, Settings
from src.exceptions import FileHandlingError
from src.logging_utils import LOGGER_NAME, get_logger, setup_logging, shutdown_logging


@pytest.fixture(autouse=True)
def clean_logging() -> None:
    shutdown_logging()
    yield
    shutdown_logging()


def test_get_logger_uses_namespace() -> None:
    assert get_logger() is logging.getLogger(LOGGER_NAME)
    assert get_logger("detector").name == f"{LOGGER_NAME}.detector"
    assert get_logger(f"{LOGGER_NAME}.tracker").name == f"{LOGGER_NAME}.tracker"


def test_setup_logging_console_only() -> None:
    logger = setup_logging(level="DEBUG", log_to_file=False)
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], logging.StreamHandler)
    assert logger.propagate is False


def test_setup_logging_writes_file(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "test.log"
    settings = Settings(
        outputs_dir=tmp_path / "outputs",
        logging=LoggingSettings(level="INFO", log_to_file=True, log_filename="test.log"),
    )
    logger = setup_logging(settings, log_file=log_file)

    assert log_file.parent.is_dir()
    get_logger("detector").info("hello file logging")
    for handler in logger.handlers:
        handler.flush()

    content = log_file.read_text(encoding="utf-8")
    assert "hello file logging" in content
    assert "visiontrack.detector" in content


def test_setup_logging_defaults_to_settings_log_file(tmp_path: Path) -> None:
    settings = Settings(
        outputs_dir=tmp_path / "outputs",
        logging=LoggingSettings(level="WARNING", log_filename="app.log"),
    )
    logger = setup_logging(settings)
    get_logger().warning("warning message")
    for handler in logger.handlers:
        handler.flush()

    assert settings.log_file.is_file()
    assert "warning message" in settings.log_file.read_text(encoding="utf-8")


def test_setup_logging_replaces_existing_handlers(tmp_path: Path) -> None:
    settings = Settings(
        outputs_dir=tmp_path / "outputs",
        logging=LoggingSettings(log_to_file=True, log_filename="once.log"),
    )
    setup_logging(settings)
    logger = setup_logging(settings)
    assert len(logger.handlers) == 2  # one console handler and one file handler


def test_setup_logging_rejects_invalid_level() -> None:
    with pytest.raises(ValueError):
        setup_logging(level="NOT_A_LEVEL", log_to_file=False)


def test_setup_logging_raises_on_unwritable_log_file(tmp_path: Path) -> None:
    # A path that points to an existing directory cannot be opened as a file.
    directory = tmp_path / "logs"
    directory.mkdir()
    with pytest.raises(FileHandlingError):
        setup_logging(settings=None, log_file=directory, log_to_file=True)


def test_shutdown_logging_removes_handlers() -> None:
    setup_logging(level="INFO", log_to_file=False)
    shutdown_logging()
    assert logging.getLogger(LOGGER_NAME).handlers == []
