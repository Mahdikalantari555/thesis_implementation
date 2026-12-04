"""Logging configuration for CropStress Agent."""

from __future__ import annotations

import logging
import sys
import warnings as _warnings
from typing import Optional

_CONFIGURED = False

FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
DATEFMT = "%H:%M:%S"


def setup_logging(level: str = "INFO", force: bool = False) -> None:
    # numpy/scipy All-NaN warnings are expected in edge patches — keep logs clean
    _warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy.*")
    _warnings.filterwarnings("ignore", message="Mean of empty slice")
    _warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    _warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
    if not any(getattr(h, "_cropstress_handler", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATEFMT))
        setattr(handler, "_cropstress_handler", True)
        root.addHandler(handler)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)
