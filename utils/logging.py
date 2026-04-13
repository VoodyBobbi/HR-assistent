"""Logging configuration for the HR assistant."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import LOG_LEVEL, LOG_FILE


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output."""

    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'

    def format(self, record):
        original_levelname = record.levelname
        log_color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        try:
            return super().format(record)
        finally:
            record.levelname = original_levelname


def _build_handlers(
    log_level: int,
    log_file: Path,
    file_mode: str,
) -> tuple[logging.Handler, logging.Handler]:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_formatter = ColoredFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)

    file_handler = logging.FileHandler(log_file, encoding='utf-8', mode=file_mode)
    file_handler.setLevel(log_level)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    return console_handler, file_handler


def _configured_logger_names(name: Optional[str]) -> set[str]:
    return {logger_name for logger_name in {name, 'telegram'} if logger_name is not None}


def _close_logger_handlers(logger_names: set[str]) -> None:
    closed_handler_ids: set[int] = set()
    for logger_name in logger_names:
        target_logger = logging.getLogger(logger_name)
        for handler in list(target_logger.handlers):
            handler_id = id(handler)
            if handler_id not in closed_handler_ids:
                handler.flush()
                handler.close()
                closed_handler_ids.add(handler_id)
        target_logger.handlers.clear()


def setup_logging(
    name: Optional[str] = None,
    level: Optional[str] = None,
    *,
    log_file: Path | None = None,
    file_mode: str = "a",
) -> logging.Logger:
    """
    Setup logging configuration with both file and console handlers.

    Args:
        name: Logger name (defaults to root logger)
        level: Logging level (defaults to config.LOG_LEVEL)
        log_file: Log file path (defaults to config.LOG_FILE)
        file_mode: File open mode for the file handler

    Returns:
        Configured logger instance
    """
    log_level = getattr(logging, level or LOG_LEVEL)
    target_log_file = Path(log_file or LOG_FILE)
    console_handler, file_handler = _build_handlers(log_level, target_log_file, file_mode)

    configured_names = _configured_logger_names(name)
    for logger_name in configured_names:
        target_logger = logging.getLogger(logger_name)
        target_logger.setLevel(log_level)
        _close_logger_handlers({logger_name})
        target_logger.propagate = False
        target_logger.addHandler(console_handler)
        target_logger.addHandler(file_handler)

    return logging.getLogger(name)


def archive_log_file(log_file: Path | None = None) -> Path | None:
    """Move the previous runtime log into an archive folder."""
    target_log_file = Path(log_file or LOG_FILE)
    if not target_log_file.exists() or target_log_file.stat().st_size == 0:
        return None

    archive_dir = target_log_file.parent / "log_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archived_log_file = archive_dir / f"{target_log_file.stem}-{timestamp}{target_log_file.suffix}"
    suffix = 1
    while archived_log_file.exists():
        archived_log_file = archive_dir / (
            f"{target_log_file.stem}-{timestamp}-{suffix}{target_log_file.suffix}"
        )
        suffix += 1

    target_log_file.replace(archived_log_file)
    return archived_log_file


def start_runtime_log_session(name: str = "bot", log_file: Path | None = None) -> logging.Logger:
    """Archive the previous runtime log and start a fresh session log."""
    target_log_file = Path(log_file or LOG_FILE)
    _close_logger_handlers(_configured_logger_names(name))
    archived_log_file = archive_log_file(target_log_file)
    logger = setup_logging(name, log_file=target_log_file, file_mode="w")
    if archived_log_file is not None:
        logger.info("Archived previous log to %s", archived_log_file)
    return logger


# Create default logger
logger = setup_logging('bot')

