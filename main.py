"""Main entry point."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from telegram import Update
from telegram.error import InvalidToken, NetworkError, TelegramError, TimedOut
from telegram.ext import Application, ContextTypes

from bot import build_telegram_application, normalize_telegram_base_url
from config import (
    RAG_IMAGE_CATALOG_FILE,
    RAG_KNOWLEDGE_DIR,
    TELEGRAM_API_URL,
    TELEGRAM_CONNECTIVITY_TIMEOUT,
    TELEGRAM_POLLING_TIMEOUT,
    TELEGRAM_PROXY,
    TELEGRAM_RETRY_DELAY_SECONDS,
)
from rag.index import vector_index
from services.knowledge_sync import (
    rebuild_knowledge_base,
    run_knowledge_sync_loop,
)
from utils.logging import logger, start_runtime_log_session
from utils.process_lock import ProcessAlreadyRunningError, build_instance_lock

_handlers_imported = False
_background_task: asyncio.Task[None] | None = None
_application: Application | None = None
_handler_registrar = None
_STARTUP_REFRESH_PROMPT = "Обновить базу знаний перед запуском? [Y/N]: "
_POLLING_NETWORK_ERROR_LOG_COOLDOWN_SECONDS = 30.0
_last_polling_network_error_logged_at: float | None = None


@dataclass(frozen=True)
class StartupKnowledgePlan:
    ready: bool
    sync_enabled: bool


_startup_knowledge_plan = StartupKnowledgePlan(ready=False, sync_enabled=True)


def _should_log_polling_network_issue() -> bool:
    global _last_polling_network_error_logged_at

    now = time.monotonic()
    if (
        _last_polling_network_error_logged_at is not None
        and now - _last_polling_network_error_logged_at < _POLLING_NETWORK_ERROR_LOG_COOLDOWN_SECONDS
    ):
        return False

    _last_polling_network_error_logged_at = now
    return True


async def _application_error_handler(
    update: object,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    del update

    error = getattr(context, "error", None)
    if error is None:
        logger.error("Telegram application error handler invoked without an exception")
        return

    if isinstance(error, (TimedOut, NetworkError)):
        if _should_log_polling_network_issue():
            logger.warning(
                "Telegram polling network issue: %s. PTB will retry automatically. %s",
                error,
                _telegram_connectivity_hint(),
            )
        return

    logger.error(
        "Unhandled Telegram application error: %s",
        error,
        exc_info=(type(error), error, error.__traceback__),
    )


async def _application_post_init(application: Application) -> None:
    """Start the background sync worker when PTB polling is ready."""
    global _background_task

    if not _startup_knowledge_plan.sync_enabled:
        logger.info("Automatic knowledge sync is disabled for this session by operator choice")
        return

    if _background_task is not None and not _background_task.done():
        return

    _background_task = application.create_task(
        run_knowledge_sync_worker(),
        name="knowledge-sync-worker",
    )
    logger.info("Knowledge sync worker started")


async def _application_post_stop(application: Application) -> None:
    """Stop the background sync worker together with the Telegram app."""
    del application
    global _background_task

    if _background_task is None:
        return

    _background_task.cancel()
    try:
        await _background_task
    except asyncio.CancelledError:
        pass
    finally:
        _background_task = None

    logger.info("Knowledge sync worker stopped")


def get_application() -> Application:
    """Return the singleton Telegram application."""
    global _application

    if _application is None:
        _application = build_telegram_application(
            post_init=_application_post_init,
            post_stop=_application_post_stop,
        )
        _application.add_error_handler(_application_error_handler)
        logger.info(
            "Bot instance created (api_url=%s, proxy=%s, trust_env=%s)",
            normalize_telegram_base_url(TELEGRAM_API_URL) or "default",
            "configured" if TELEGRAM_PROXY else "system/auto",
            True,
        )
        if _handler_registrar is not None:
            _handler_registrar(_application)
    return _application


async def setup_bot() -> None:
    """Import handlers and register them once."""
    global _handler_registrar, _handlers_imported

    logger.info("Bot starting up...")
    if _handlers_imported:
        return

    try:
        from handlers.telegram import register_handlers

        _handler_registrar = register_handlers
        logger.info("Handlers imported successfully")
        _handlers_imported = True
    except Exception as exc:
        logger.error("Error importing handlers: %s", exc, exc_info=True)
        raise


def _telegram_api_host() -> str:
    """Return the visible Telegram API host without leaking the bot token."""
    try:
        base_url = normalize_telegram_base_url(TELEGRAM_API_URL)
        return urlparse(base_url or "https://api.telegram.org/bot{token}").netloc or "Telegram API"
    except Exception:
        if TELEGRAM_API_URL:
            return urlparse(TELEGRAM_API_URL).netloc or "configured Telegram API URL"
        return "Telegram API"


def _telegram_connectivity_hint() -> str:
    """Explain which configuration to check when Telegram is unreachable."""
    if TELEGRAM_PROXY or TELEGRAM_API_URL:
        return "Check TELEGRAM_PROXY / TELEGRAM_API_URL and outbound access to Telegram."
    return (
        "python-telegram-bot uses HTTPX with trust_env=True. "
        "If direct access to Telegram is blocked, set TELEGRAM_PROXY or TELEGRAM_API_URL."
    )


async def _probe_telegram_api() -> str:
    """Perform a short getMe probe to verify Telegram connectivity."""
    probe_application = build_telegram_application(
        request_timeout=float(TELEGRAM_CONNECTIVITY_TIMEOUT),
        get_updates_request_timeout=float(TELEGRAM_CONNECTIVITY_TIMEOUT),
    )

    try:
        await probe_application.bot.initialize()
        bot_info = probe_application.bot.bot
        username = getattr(bot_info, "username", None)
        if not username:
            raise RuntimeError("Telegram API getMe response did not include a bot username")
        return username
    finally:
        try:
            await probe_application.bot.shutdown()
        except Exception:
            pass


async def wait_for_telegram_connectivity() -> None:
    """Wait until the Telegram API becomes reachable."""
    logger.info(
        "Checking Telegram API connectivity via %s (timeout=%ss)",
        _telegram_api_host(),
        TELEGRAM_CONNECTIVITY_TIMEOUT,
    )
    attempt = 0

    while True:
        attempt += 1
        try:
            username = await _probe_telegram_api()
            logger.info("Bot started: @%s", username)
            return
        except asyncio.CancelledError:
            raise
        except InvalidToken as exc:
            logger.error("Invalid Telegram bot token: %s", exc)
            raise
        except TimedOut:
            logger.warning(
                "Telegram API check timed out on attempt %s after %ss. %s Retrying in %.1f seconds",
                attempt,
                TELEGRAM_CONNECTIVITY_TIMEOUT,
                _telegram_connectivity_hint(),
                TELEGRAM_RETRY_DELAY_SECONDS,
            )
        except NetworkError as exc:
            logger.warning(
                "Telegram API connection failed on attempt %s: %s. %s Retrying in %.1f seconds",
                attempt,
                exc,
                _telegram_connectivity_hint(),
                TELEGRAM_RETRY_DELAY_SECONDS,
            )
        except TelegramError as exc:
            logger.error("Telegram startup failed: %s", exc)
            raise
        except RuntimeError as exc:
            logger.error("Telegram startup failed: %s", exc)
            raise
        except Exception as exc:
            logger.warning(
                "Could not connect to Telegram API on attempt %s: %s. Retrying in %.1f seconds",
                attempt,
                exc,
                TELEGRAM_RETRY_DELAY_SECONDS,
            )
        await asyncio.sleep(TELEGRAM_RETRY_DELAY_SECONDS)


def _parse_refresh_choice(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized == "n":
        return False
    if normalized == "y":
        return True
    return None


def _read_single_refresh_choice(prompt: str) -> str:
    stdout = getattr(sys, "stdout", None)
    stdin = getattr(sys, "stdin", None)
    if stdout is None or stdin is None:
        raise EOFError

    stdout.write(prompt)
    stdout.flush()

    if os.name == "nt":
        import msvcrt

        while True:
            char = msvcrt.getwch()
            if char in {"\x00", "\xe0"}:
                msvcrt.getwch()
                continue
            if char == "\x03":
                raise KeyboardInterrupt
            if _parse_refresh_choice(char) is None:
                continue

            stdout.write(char.upper())
            stdout.write("\n")
            stdout.flush()
            return char

    import termios
    import tty

    fd = stdin.fileno()
    original_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        while True:
            char = stdin.read(1)
            if char == "\x03":
                raise KeyboardInterrupt
            if char == "\x04":
                raise EOFError
            if _parse_refresh_choice(char) is None:
                continue

            stdout.write(char.upper())
            stdout.write("\n")
            stdout.flush()
            return char
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original_settings)


async def _read_console_input(prompt: str) -> str:
    return await asyncio.to_thread(_read_single_refresh_choice, prompt)


async def prompt_for_knowledge_refresh() -> bool | None:
    """Ask the operator whether to refresh the knowledge base before startup."""
    stdin = getattr(sys, "stdin", None)
    if stdin is None or not stdin.isatty():
        logger.info("Console input is unavailable; startup knowledge refresh prompt skipped")
        return None

    while True:
        try:
            answer = await _read_console_input(_STARTUP_REFRESH_PROMPT)
        except EOFError:
            logger.info("Console input reached EOF; continuing without forced knowledge refresh")
            return None

        decision = _parse_refresh_choice(answer)
        if decision is not None:
            return decision


async def _knowledge_base_is_ready() -> bool:
    """Return True when an indexed knowledge base and image catalog already exist."""
    if not RAG_KNOWLEDGE_DIR.exists() or not any(RAG_KNOWLEDGE_DIR.glob("*.txt")):
        return False
    if not RAG_IMAGE_CATALOG_FILE.exists():
        return False

    stats = await asyncio.to_thread(vector_index.get_stats)
    if "error" in stats:
        logger.warning("Could not inspect existing vector index: %s", stats["error"])
        return False
    return stats.get("total_documents", 0) > 0


async def prepare_knowledge_base_on_startup() -> StartupKnowledgePlan:
    """Optionally refresh the knowledge base before Telegram polling starts."""
    try:
        refresh_requested = await prompt_for_knowledge_refresh()
        if refresh_requested is True:
            logger.info("Startup knowledge refresh requested from console")
            knowledge_result = await rebuild_knowledge_base(force_site_sync=True)
            logger.info(
                "Knowledge base refreshed before startup: %s indexed chunks, %s images",
                knowledge_result.get("indexed_chunks", 0),
                knowledge_result.get("image_catalog_count", 0),
            )
            return StartupKnowledgePlan(ready=True, sync_enabled=True)

        knowledge_ready = await _knowledge_base_is_ready()

        if refresh_requested is False:
            if knowledge_ready:
                logger.info("Startup knowledge refresh skipped by operator; using existing knowledge base as-is")
            else:
                logger.warning(
                    "Startup knowledge refresh skipped by operator; knowledge base is missing or incomplete"
                )
            return StartupKnowledgePlan(ready=knowledge_ready, sync_enabled=True)

        if knowledge_ready:
            logger.info("Using existing knowledge base without forced refresh")
            return StartupKnowledgePlan(ready=True, sync_enabled=True)

        logger.warning(
            "Knowledge base is missing or incomplete. Startup continues without automatic rebuild; "
            "use Y at launch or wait for the scheduled weekly refresh."
        )
        return StartupKnowledgePlan(ready=False, sync_enabled=True)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("Could not prepare knowledge base on startup: %s", exc, exc_info=True)
        return StartupKnowledgePlan(ready=False, sync_enabled=True)


async def run_knowledge_sync_worker() -> None:
    """Run only the scheduled background refresh loop."""
    await run_knowledge_sync_loop()


async def prepare_startup() -> StartupKnowledgePlan:
    """Perform all async startup work before blocking polling begins."""
    await setup_bot()
    knowledge_plan = await prepare_knowledge_base_on_startup()
    await wait_for_telegram_connectivity()
    return knowledge_plan


def run_polling_forever() -> None:
    """Run Telegram polling until the process is stopped."""
    logger.info("Starting bot polling...")
    get_application().run_polling(
        timeout=TELEGRAM_POLLING_TIMEOUT,
        drop_pending_updates=True,
        bootstrap_retries=-1,
        allowed_updates=Update.ALL_TYPES,
    )


def main() -> None:
    """Run the Telegram bot."""
    global _startup_knowledge_plan

    try:
        _startup_knowledge_plan = asyncio.run(prepare_startup())
        run_polling_forever()
    except KeyboardInterrupt:
        logger.info("Bot stopped by user (Ctrl+C)")
    except Exception as exc:
        logger.error("Fatal error: %s", exc, exc_info=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    instance_lock = build_instance_lock(Path(__file__).resolve().parent)
    try:
        instance_lock.acquire()
    except ProcessAlreadyRunningError:
        logger.error("Another bot instance is already running. Stop it before starting a new one.")
        raise SystemExit(1)

    try:
        start_runtime_log_session()
        logger.info("=" * 60)
        logger.info("HR Assistant Bot - Starting")
        logger.info("Log session started (pid=%s)", os.getpid())
        logger.info("=" * 60)
        main()
    except KeyboardInterrupt:
        logger.info("Bot stopped")
    except Exception as exc:
        logger.error("Startup error: %s", exc, exc_info=True)
    finally:
        instance_lock.release()
