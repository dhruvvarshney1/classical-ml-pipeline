"""
logger.py — Centralized logging factory.

Usage in any module:
    from logger import get_logger
    logger = get_logger(__name__)
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import CFG

_initialized: bool = False


def _initialize_root_logger() -> None:
    """
    Configure the root logger once at process startup.

    Subsequent calls to get_logger() return child loggers that
    inherit this configuration automatically.
    """
    global _initialized

    if _initialized:
        return

    cfg = CFG.logging

    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(cfg.level)

    formatter = logging.Formatter(
        fmt=cfg.fmt,
        datefmt=cfg.datefmt,
    )

    # -- Console handler --
    if cfg.console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(cfg.level)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    # -- Rotating file handler --
    if cfg.file:
        log_path = cfg.log_dir / cfg.log_filename
        file_handler = RotatingFileHandler(
            filename=str(log_path),
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(cfg.level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    _initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    The root logger is initialised on the first call so callers
    need no setup code beyond importing this function.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
    """
    _initialize_root_logger()
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Backward-compat alias used by tune.py (setup_logger)
# ---------------------------------------------------------------------------

def setup_logger(name: str) -> logging.Logger:
    """Alias for get_logger kept for backward compatibility."""
    return get_logger(name)
