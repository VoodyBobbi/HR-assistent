"""Tests for Telegram startup helpers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from telegram.error import NetworkError

import main
from bot import normalize_telegram_base_url


def test_normalize_telegram_base_url_supports_legacy_template():
    assert (
        normalize_telegram_base_url("https://example.com/bot{0}/{1}")
        == "https://example.com/bot{token}"
    )


def test_telegram_api_host_uses_custom_base_url(monkeypatch):
    monkeypatch.setattr(main, "TELEGRAM_API_URL", "https://example.com/bot{0}/{1}")

    assert main._telegram_api_host() == "example.com"


def test_get_application_registers_error_handler(monkeypatch):
    application = Mock()

    monkeypatch.setattr(main, "_application", None)
    monkeypatch.setattr(main, "_handler_registrar", None)
    monkeypatch.setattr(main, "build_telegram_application", Mock(return_value=application))

    result = main.get_application()

    assert result is application
    application.add_error_handler.assert_called_once_with(main._application_error_handler)


def test_telegram_connectivity_hint_without_proxy(monkeypatch):
    monkeypatch.setattr(main, "TELEGRAM_API_URL", None)
    monkeypatch.setattr(main, "TELEGRAM_PROXY", None)

    assert "trust_env=True" in main._telegram_connectivity_hint()


def test_parse_refresh_choice():
    assert main._parse_refresh_choice("Y") is True
    assert main._parse_refresh_choice("y") is True
    assert main._parse_refresh_choice("N") is False
    assert main._parse_refresh_choice("n") is False
    assert main._parse_refresh_choice("") is None
    assert main._parse_refresh_choice("yes") is None
    assert main._parse_refresh_choice("later") is None


def test_read_single_refresh_choice_ignores_invalid_keys(monkeypatch):
    stdout = Mock()
    stdin = Mock()
    fake_msvcrt = SimpleNamespace(getwch=Mock(side_effect=["x", "1", "y"]))

    monkeypatch.setattr(main.os, "name", "nt", raising=False)
    monkeypatch.setattr(main.sys, "stdout", stdout)
    monkeypatch.setattr(main.sys, "stdin", stdin)
    monkeypatch.setitem(main.sys.modules, "msvcrt", fake_msvcrt)

    result = main._read_single_refresh_choice("Prompt [Y/N]: ")

    assert result == "y"
    assert stdout.write.call_args_list == [
        call("Prompt [Y/N]: "),
        call("Y"),
        call("\n"),
    ]


@pytest.mark.asyncio
async def test_read_console_input_uses_single_choice_reader(monkeypatch):
    reader = Mock(return_value="n")

    monkeypatch.setattr(main, "_read_single_refresh_choice", reader)

    result = await main._read_console_input("Prompt [Y/N]: ")

    assert result == "n"
    reader.assert_called_once_with("Prompt [Y/N]: ")


@pytest.mark.asyncio
async def test_prompt_for_knowledge_refresh_reads_console(monkeypatch):
    stdin = Mock()
    stdin.isatty.return_value = True

    monkeypatch.setattr(main.sys, "stdin", stdin)
    monkeypatch.setattr(main, "_read_console_input", AsyncMock(return_value="Y"))

    assert await main.prompt_for_knowledge_refresh() is True


@pytest.mark.asyncio
async def test_prepare_knowledge_base_on_startup_uses_existing_base(monkeypatch):
    monkeypatch.setattr(main, "prompt_for_knowledge_refresh", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "_knowledge_base_is_ready", AsyncMock(return_value=True))

    plan = await main.prepare_knowledge_base_on_startup()

    assert plan == main.StartupKnowledgePlan(ready=True, sync_enabled=True)


@pytest.mark.asyncio
async def test_prepare_knowledge_base_on_startup_does_not_initialize_missing_base_without_explicit_yes(monkeypatch):
    rebuild = AsyncMock()

    monkeypatch.setattr(main, "prompt_for_knowledge_refresh", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "_knowledge_base_is_ready", AsyncMock(return_value=False))
    monkeypatch.setattr(main, "rebuild_knowledge_base", rebuild)

    plan = await main.prepare_knowledge_base_on_startup()

    assert plan == main.StartupKnowledgePlan(ready=False, sync_enabled=True)
    rebuild.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepare_knowledge_base_on_startup_forces_rebuild(monkeypatch):
    rebuild = AsyncMock(return_value={"indexed_chunks": 7, "image_catalog_count": 3})

    monkeypatch.setattr(main, "prompt_for_knowledge_refresh", AsyncMock(return_value=True))
    monkeypatch.setattr(main, "rebuild_knowledge_base", rebuild)

    plan = await main.prepare_knowledge_base_on_startup()

    assert plan == main.StartupKnowledgePlan(ready=True, sync_enabled=True)
    rebuild.assert_awaited_once_with(force_site_sync=True)


@pytest.mark.asyncio
async def test_prepare_knowledge_base_on_startup_respects_explicit_no(monkeypatch):
    rebuild = AsyncMock()

    monkeypatch.setattr(main, "prompt_for_knowledge_refresh", AsyncMock(return_value=False))
    monkeypatch.setattr(main, "_knowledge_base_is_ready", AsyncMock(return_value=False))
    monkeypatch.setattr(main, "rebuild_knowledge_base", rebuild)

    plan = await main.prepare_knowledge_base_on_startup()

    assert plan == main.StartupKnowledgePlan(ready=False, sync_enabled=True)
    rebuild.assert_not_awaited()


@pytest.mark.asyncio
async def test_application_post_init_skips_background_sync_when_disabled(monkeypatch):
    application = Mock()
    application.create_task = Mock()

    monkeypatch.setattr(
        main,
        "_startup_knowledge_plan",
        main.StartupKnowledgePlan(ready=False, sync_enabled=False),
    )
    monkeypatch.setattr(main, "_background_task", None)

    await main._application_post_init(application)

    application.create_task.assert_not_called()


@pytest.mark.asyncio
async def test_application_error_handler_logs_network_issue_once(monkeypatch):
    warning = Mock()
    error = Mock()

    monkeypatch.setattr(main.logger, "warning", warning)
    monkeypatch.setattr(main.logger, "error", error)
    monkeypatch.setattr(main, "_should_log_polling_network_issue", Mock(return_value=True))

    context = Mock()
    context.error = NetworkError("proxy connection failed")

    await main._application_error_handler(None, context)

    warning.assert_called_once()
    error.assert_not_called()


@pytest.mark.asyncio
async def test_application_error_handler_suppresses_repeated_network_issue_logs(monkeypatch):
    warning = Mock()

    monkeypatch.setattr(main.logger, "warning", warning)
    monkeypatch.setattr(main, "_should_log_polling_network_issue", Mock(return_value=False))

    context = Mock()
    context.error = NetworkError("proxy connection failed")

    await main._application_error_handler(None, context)

    warning.assert_not_called()


@pytest.mark.asyncio
async def test_wait_for_telegram_connectivity_retries_after_timeout(monkeypatch):
    probe = AsyncMock(side_effect=[asyncio.TimeoutError(), "test_bot"])
    sleep = AsyncMock()
    info = Mock()
    warning = Mock()

    monkeypatch.setattr(main, "_probe_telegram_api", probe)
    monkeypatch.setattr(main.asyncio, "sleep", sleep)
    monkeypatch.setattr(main.logger, "info", info)
    monkeypatch.setattr(main.logger, "warning", warning)

    await main.wait_for_telegram_connectivity()

    assert probe.await_count == 2
    sleep.assert_awaited_once_with(main.TELEGRAM_RETRY_DELAY_SECONDS)
    assert warning.call_count == 1
    assert info.call_args_list[-1].args == ("Bot started: @%s", "test_bot")


@pytest.mark.asyncio
async def test_wait_for_telegram_connectivity_raises_on_fatal_error(monkeypatch):
    error = Mock()

    monkeypatch.setattr(
        main,
        "_probe_telegram_api",
        AsyncMock(side_effect=RuntimeError("Unauthorized")),
    )
    monkeypatch.setattr(main.logger, "error", error)

    with pytest.raises(RuntimeError, match="Unauthorized"):
        await main.wait_for_telegram_connectivity()

    assert error.call_args_list[-1].args[0] == "Telegram startup failed: %s"
    assert str(error.call_args_list[-1].args[1]) == "Unauthorized"
