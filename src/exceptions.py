"""Project exception hierarchy.

Catch ``VisionTrackError`` to handle any error raised by this project.
"""

from __future__ import annotations


class VisionTrackError(Exception):
    """Base class for all VisionTrack AI errors."""


class ConfigurationError(VisionTrackError):
    """Raised when a configuration value is missing or invalid."""


class ValidationError(VisionTrackError):
    """Raised when user input (paths, files, parameters) is invalid."""


class FileHandlingError(VisionTrackError):
    """Raised when a file or directory operation fails."""


class ModelError(VisionTrackError):
    """Raised when a model cannot be loaded or used."""


class ProcessingError(VisionTrackError):
    """Raised when image or video processing fails."""
