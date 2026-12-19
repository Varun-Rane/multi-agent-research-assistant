"""Structured logging configuration for the multi-agent research system."""

from __future__ import annotations

import logging
import os
import sys
from typing import Final

_DEFAULT_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
_DEFAULT_DATEFMT: Final[str] = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure root application logging once and return the package logger.

    Args:
        level: Optional log level name (e.g. ``"INFO"``, ``"DEBUG"``). Defaults to
            the ``LOG_LEVEL`` environment variable or ``"INFO"``.

    Returns:
        Configured ``research_assistant`` logger instance.
    """
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, resolved_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)
        )
        root_logger.addHandler(handler)

    root_logger.setLevel(numeric_level)

    app_logger = logging.getLogger("research_assistant")
    app_logger.setLevel(numeric_level)
    return app_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``research_assistant`` namespace."""
    configure_logging()
    return logging.getLogger(f"research_assistant.{name}")
