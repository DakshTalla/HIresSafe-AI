"""
logger.py

Provides a single, consistently-formatted logger factory used across
the whole project instead of scattered `print()` statements.
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger for the given module name.

    Args:
        name: usually `__name__` of the calling module.

    Returns:
        logging.Logger: configured logger (idempotent — safe to call
        multiple times without adding duplicate handlers).
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    return logger
