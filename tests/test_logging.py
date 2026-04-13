"""Tests for runtime logging clarity."""

from __future__ import annotations

import logging

from utils import logging as logging_utils


def test_colored_formatter_restores_record_levelname():
    formatter = logging_utils.ColoredFormatter("%(levelname)s - %(message)s")
    record = logging.LogRecord(
        name="bot",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="hello",
        args=(),
        exc_info=None,
    )

    formatted = formatter.format(record)

    assert "hello" in formatted
    assert record.levelname == "INFO"


def test_archive_log_file_moves_previous_runtime_log(tmp_path):
    log_file = tmp_path / "bot.log"
    log_file.write_text("previous session", encoding="utf-8")

    archived = logging_utils.archive_log_file(log_file)

    assert archived is not None
    assert archived.exists()
    assert archived.parent == tmp_path / "log_archive"
    assert archived.read_text(encoding="utf-8") == "previous session"
    assert not log_file.exists()


def test_start_runtime_log_session_creates_clean_current_log(tmp_path):
    log_file = tmp_path / "bot.log"
    log_file.write_text("old data", encoding="utf-8")

    logger = logging_utils.start_runtime_log_session("bot-runtime-test", log_file=log_file)
    logger.info("fresh session")

    archived_logs = list((tmp_path / "log_archive").glob("bot-*.log"))
    assert len(archived_logs) == 1
    assert archived_logs[0].read_text(encoding="utf-8") == "old data"

    current_contents = log_file.read_text(encoding="utf-8")
    assert "fresh session" in current_contents
    assert "old data" not in current_contents
    assert "\x1b[" not in current_contents
