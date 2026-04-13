"""Tests for Telegram handlers."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from config import BotMode
from handlers.telegram import cmd_stats, handle_text_message, handle_voice_message
from services.hr_assistant import AI_UNAVAILABLE_RESPONSE


@pytest.mark.asyncio
async def test_cmd_stats_logs_sources_to_console_and_hides_them_from_user():
    message = Mock()
    message.reply_text = AsyncMock()
    update = SimpleNamespace(effective_message=message)
    context = Mock()

    with patch(
        "rag.query.get_knowledge_base_stats",
        return_value={
            "total_documents": 7,
            "persist_directory": "C:/tmp/chroma",
        },
    ), patch(
        "handlers.telegram.get_knowledge_sync_status",
        return_value={
            "last_knowledge_build_at": "2026-04-13T10:00:00+00:00",
            "last_site_run_at": "2026-04-13T11:00:00+00:00",
            "source_documents": "3",
            "knowledge_files": "12",
            "knowledge_images": "5",
            "pages_scraped": "8",
            "sources": "https://example.com/career",
        },
    ), patch("handlers.telegram.logger.info") as info:
        await cmd_stats(update, context)

    sent_text = message.reply_text.await_args.args[0]
    assert "Источники парсинга" not in sent_text
    info.assert_any_call("Knowledge sources: %s", "https://example.com/career")


@pytest.mark.asyncio
async def test_handle_text_message_skips_tts_when_ai_is_unavailable():
    message = Mock()
    message.chat_id = 123
    message.text = "Какие вакансии открыты?"
    message.reply_text = AsyncMock()

    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=42),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_chat_action=AsyncMock(),
            send_voice=AsyncMock(),
        )
    )

    with patch(
        "handlers.telegram.route_text_request",
        AsyncMock(
            return_value={
                "text": AI_UNAVAILABLE_RESPONSE,
                "ai_unavailable": True,
                "attachment_image_path": None,
                "attachment_image_caption": None,
            }
        ),
    ), patch(
        "handlers.telegram.user_sessions.get_mode",
        return_value=BotMode.VOICE,
    ), patch(
        "handlers.telegram.generate_voice_response",
        AsyncMock(),
    ) as generate_voice:
        await handle_text_message(update, context)

    message.reply_text.assert_awaited_once_with(AI_UNAVAILABLE_RESPONSE)
    generate_voice.assert_not_awaited()
    context.bot.send_voice.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_voice_message_replies_only_with_ai_unavailable_message():
    message = Mock()
    message.chat_id = 123
    message.voice = SimpleNamespace(file_id="voice-file-id")
    message.reply_text = AsyncMock()

    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=42),
    )
    context = SimpleNamespace(
        bot=SimpleNamespace(
            send_chat_action=AsyncMock(),
            send_voice=AsyncMock(),
        )
    )

    with patch(
        "handlers.telegram._download_telegram_file",
        AsyncMock(return_value=b"voice-bytes"),
    ), patch(
        "handlers.telegram.save_file_async",
        AsyncMock(return_value=Path("C:/tmp/test.ogg")),
    ), patch(
        "handlers.telegram.route_voice_request",
        AsyncMock(return_value={"text": AI_UNAVAILABLE_RESPONSE, "ai_unavailable": True}),
    ):
        await handle_voice_message(update, context)

    message.reply_text.assert_awaited_once_with(AI_UNAVAILABLE_RESPONSE)
    context.bot.send_voice.assert_not_awaited()
