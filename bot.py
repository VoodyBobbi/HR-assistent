"""Telegram application bootstrap built on python-telegram-bot."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from telegram.ext import Application, ApplicationBuilder
from telegram.request import HTTPXRequest

from config import (
    TELEGRAM_API_URL,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_FILE_URL,
    TELEGRAM_LOG_LEVEL,
    TELEGRAM_POLLING_TIMEOUT,
    TELEGRAM_PROXY,
    TELEGRAM_REQUEST_TIMEOUT,
)


def normalize_telegram_base_url(value: str | None) -> str | None:
    """Normalize Telegram API URL templates into PTB base URLs."""
    if not value:
        return None

    normalized = value.strip()
    if "{1}" in normalized:
        normalized = normalized.replace("{1}", "")
    if "{0}" in normalized:
        normalized = normalized.replace("{0}", "{token}")
    return normalized.rstrip("/")


def _build_request(read_timeout: float) -> HTTPXRequest:
    return HTTPXRequest(
        read_timeout=read_timeout,
        write_timeout=read_timeout,
        connect_timeout=read_timeout,
        pool_timeout=read_timeout,
        proxy=TELEGRAM_PROXY,
        httpx_kwargs={"trust_env": True},
    )


LifecycleHook = Callable[[Application], Awaitable[None]]


def build_telegram_application(
    post_init: LifecycleHook | None = None,
    post_stop: LifecycleHook | None = None,
    post_shutdown: LifecycleHook | None = None,
    request_timeout: float | None = None,
    get_updates_request_timeout: float | None = None,
) -> Application:
    """Create a PTB application that supports explicit and system proxy settings."""
    effective_request_timeout = float(request_timeout or TELEGRAM_REQUEST_TIMEOUT)
    effective_updates_timeout = float(
        get_updates_request_timeout
        or max(float(TELEGRAM_REQUEST_TIMEOUT), float(TELEGRAM_POLLING_TIMEOUT) + 5.0)
    )

    builder = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN)
    builder = builder.request(_build_request(effective_request_timeout))
    builder = builder.get_updates_request(_build_request(effective_updates_timeout))

    base_url = normalize_telegram_base_url(TELEGRAM_API_URL)
    if base_url:
        builder = builder.base_url(base_url)

    base_file_url = normalize_telegram_base_url(TELEGRAM_FILE_URL)
    if base_file_url:
        builder = builder.base_file_url(base_file_url)

    if post_init is not None:
        builder = builder.post_init(post_init)
    if post_stop is not None:
        builder = builder.post_stop(post_stop)
    if post_shutdown is not None:
        builder = builder.post_shutdown(post_shutdown)

    return builder.build()


logging.getLogger("telegram").setLevel(
    getattr(logging, TELEGRAM_LOG_LEVEL, logging.CRITICAL)
)
