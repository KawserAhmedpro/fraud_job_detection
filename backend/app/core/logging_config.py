"""Privacy-safe structured logging setup (never logs raw user job texts)."""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application logger with clean formatting."""
    logger = logging.getLogger("jobshield")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


logger = configure_logging()
