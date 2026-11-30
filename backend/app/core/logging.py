"""Structured logging configuration for NEURAWATT."""

from __future__ import annotations

import logging
import sys
from typing import Optional


class StructuredFormatter(logging.Formatter):
    """Compact key=value structured log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, "%Y-%m-%dT%H:%M:%S")
        base = (
            f"ts={timestamp} level={record.levelname} "
            f"logger={record.name} msg={record.getMessage()!r}"
        )
        if record.exc_info:
            base += f" exc={self.formatException(record.exc_info)!r}"
        return base


def setup_logging(level: Optional[str] = None) -> None:
    """Configure root logger with structured formatting."""
    log_level = getattr(logging, (level or "INFO").upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(log_level)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(StructuredFormatter())


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
