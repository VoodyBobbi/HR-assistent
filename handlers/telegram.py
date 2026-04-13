"""Telegram handlers for the HR assistant."""

from __future__ import annotations

from pathlib import Path

from telegram import Message, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import (
    DEFAULT_MODE,
    DOCUMENTS_DIR,
    IMAGE_EXTENSIONS,
    IMAGE_MIME_TYPES,
    KNOWLEDGE_UPLOAD_EXTENSIONS,
    KNOWLEDGE_UPLOAD_MIME_TYPES,
    BotMode,
)
from services.hr_assistant import (
    HELP_TEXT,
    WELCOME_TEXT,
    generate_voice_response,
    get_available_voices,
    get_voice_info,
    route_image_generation_request,
    route_image_request,
    route_text_request,
    route_voice_request,
)
from services.knowledge_sync import get_knowledge_sync_status, rebuild_knowledge_base
from utils.helpers import cleanup_file, cleanup_files, save_file_async, user_sessions
from utils.logging import logger

_handlers_registered = False


def _require_message(update: Update) -> Message | None:
    return update.effective_message


def _document_suffix(document) -> str:
    return Path(document.file_name or "").suffix.lower()


def is_knowledge_upload(document) -> bool:
    suffix = _document_suffix(document)
    return (
        document.mime_type in KNOWLEDGE_UPLOAD_MIME_TYPES
        or suffix in KNOWLEDGE_UPLOAD_EXTENSIONS
    )


def is_image_document(document) -> bool:
    suffix = _document_suffix(document)
    return document.mime_type in IMAGE_MIME_TYPES or suffix in IMAGE_EXTENSIONS


async def _download_telegram_file(
    context: ContextTypes.DEFAULT_TYPE,
    file_id: str,
) -> bytes:
    file_info = await context.bot.get_file(file_id)
    return bytes(await file_info.download_as_bytearray())


async def process_document_upload(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    document,
) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    if not is_knowledge_upload(document):
        await message.reply_text(
            "Неподдерживаемый тип файла. Используйте PDF, DOCX, TXT, MD, XLSX или XLS."
        )
        return

    max_size = 20 * 1024 * 1024
    if (document.file_size or 0) > max_size:
        await message.reply_text(
            f"Файл слишком большой: {(document.file_size or 0) / 1024 / 1024:.1f} MB. Максимум 20 MB."
        )
        return

    try:
        safe_name = Path(document.file_name or f"{document.file_unique_id}.bin").name
        await message.reply_text("Сохраняю документ в data/documents...")
        file_bytes = await _download_telegram_file(context, document.file_id)
        file_path = DOCUMENTS_DIR / safe_name
        file_path.write_bytes(file_bytes)

        await message.reply_text(
            "Документ сохранён. Запускаю AI-анализ и пересборку базы знаний..."
        )

        state = await rebuild_knowledge_base()
        logger.info("User %s uploaded knowledge source %s", user.id, safe_name)

        await message.reply_text(
            (
                "Документ обработан и добавлен в knowledge base.\n\n"
                f"Файл: {safe_name}\n"
                f"Knowledge-файлов: {state.get('knowledge_files_count', 0)}\n"
                f"Фрагментов в RAG: {state.get('indexed_chunks', 0)}"
            )
        )
    except Exception as exc:
        logger.error("Error uploading document: %s", exc, exc_info=True)
        await message.reply_text(f"Не удалось обработать документ: {exc}")


async def _send_generated_image(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    response: dict,
) -> None:
    message = _require_message(update)
    if message is None:
        return

    image_path = Path(response["image_path"])
    try:
        await context.bot.send_chat_action(message.chat_id, ChatAction.UPLOAD_PHOTO)
        with image_path.open("rb") as photo:
            caption = response.get("revised_prompt", "")
            if len(caption) > 1024:
                caption = caption[:1021] + "..."
            await context.bot.send_photo(
                message.chat_id,
                photo,
                caption=caption if caption else None,
            )
    finally:
        cleanup_file(image_path)


async def _send_attachment_image(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    image_path: str,
    caption: str | None = None,
) -> None:
    message = _require_message(update)
    if message is None:
        return

    file_path = Path(image_path)
    if not file_path.exists():
        logger.warning("Attachment image %s does not exist", image_path)
        return

    final_caption = caption
    if final_caption and len(final_caption) > 1024:
        final_caption = final_caption[:1021] + "..."

    await context.bot.send_chat_action(message.chat_id, ChatAction.UPLOAD_PHOTO)
    with file_path.open("rb") as photo:
        await context.bot.send_photo(
            message.chat_id,
            photo,
            caption=final_caption if final_caption else None,
        )


async def _send_image_generation(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    user_id: int,
    prompt: str,
    original_text: str,
) -> None:
    message = _require_message(update)
    if message is None:
        return

    response = await route_image_generation_request(
        user_id=user_id,
        prompt=prompt,
        original_text=original_text,
    )
    await message.reply_text(response["text"])
    if response.get("has_image") and response.get("image_path"):
        await _send_generated_image(update, context, response)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context

    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    logger.info("User %s started the bot", user.id)
    user_sessions.clear_history(user.id)
    user_sessions.set_mode(user.id, DEFAULT_MODE)
    await message.reply_text(WELCOME_TEXT)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context

    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    logger.info("User %s requested help", user.id)
    await message.reply_text(HELP_TEXT)


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context

    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    user_sessions.clear_history(user.id)
    await message.reply_text(
        "История диалога очищена. Можете задать новый вопрос по вакансиям или условиям работы."
    )


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context

    message = _require_message(update)
    if message is None:
        return

    from rag.query import get_knowledge_base_stats

    stats = get_knowledge_base_stats()
    if "error" in stats:
        await message.reply_text(
            f"Не удалось получить статистику базы знаний: {stats['error']}"
        )
        return

    sync_status = get_knowledge_sync_status()
    logger.info("Knowledge sources: %s", sync_status["sources"] or "none")
    text = (
        "Статистика базы знаний\n\n"
        f"Документов в индексе: {stats.get('total_documents', 0)}\n"
        f"Директория индекса: {stats.get('persist_directory', 'N/A')}\n"
        f"Последняя сборка knowledge base: {sync_status['last_knowledge_build_at']}\n"
        f"Последний web-парсинг: {sync_status['last_site_run_at']}\n"
        f"Исходных документов в data/documents: {sync_status['source_documents']}\n"
        f"AI knowledge-файлов: {sync_status['knowledge_files']}\n"
        f"Картинок в каталоге базы: {sync_status['knowledge_images']}\n"
        f"Страниц и постов из web-источников: {sync_status['pages_scraped']}"
    )
    await message.reply_text(text)


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    if not context.args:
        await message.reply_text(
            (
                f"Текущий режим: {user_sessions.get_mode(user.id)}\n\n"
                "Доступные режимы:\n"
                "- rag: текстовые ответы по HR-базе знаний\n"
                "- voice: ответы по той же базе знаний, но ещё и голосом\n\n"
                "Использование: /mode <режим>"
            )
        )
        return

    new_mode = context.args[0].lower()
    valid_modes = [BotMode.RAG, BotMode.VOICE]
    if new_mode not in valid_modes:
        await message.reply_text(
            f"Неизвестный режим: {new_mode}. Доступно: {', '.join(valid_modes)}."
        )
        return

    user_sessions.set_mode(user.id, new_mode)
    descriptions = {
        BotMode.RAG: "Режим HR-базы знаний включён.",
        BotMode.VOICE: "Голосовой режим включён.",
    }
    await message.reply_text(descriptions[new_mode])


async def cmd_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    if not context.args:
        current_voice = user_sessions.get_voice(user.id)
        current_info = get_voice_info(current_voice)
        await message.reply_text(
            (
                f"Текущий голос: {current_info['name']} ({current_voice})\n"
                f"Тип: {current_info['type']}\n\n"
                f"{get_available_voices()}\n\n"
                "Использование: /voice <название>"
            )
        )
        return

    new_voice = context.args[0].lower()
    user_sessions.set_voice(user.id, new_voice)
    voice_info = get_voice_info(new_voice)
    await message.reply_text(
        (
            "Голос обновлён.\n\n"
            f"{voice_info['name']} ({new_voice})\n"
            f"Тип: {voice_info['type']}\n"
            f"{voice_info['description']}"
        )
    )


async def cmd_voices(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context

    message = _require_message(update)
    if message is None:
        return

    await message.reply_text(get_available_voices())


async def cmd_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None:
        return

    if not context.args:
        await message.reply_text(
            'Использование: /image <описание>. Можно и обычным текстом: "Нарисуй этап монтажа".'
        )
        return

    prompt = " ".join(context.args).strip()
    await _send_image_generation(update, context, user.id, prompt, prompt)


async def handle_text_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None or not message.text:
        return

    await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)
    response = await route_text_request(user.id, message.text)

    if response.get("has_image") and response.get("image_path"):
        await message.reply_text(response["text"])
        await _send_generated_image(update, context, response)
        return

    if user_sessions.get_mode(user.id) == BotMode.VOICE:
        voice_path = None
        try:
            await message.reply_text(response["text"])
            if response.get("attachment_image_path"):
                await _send_attachment_image(
                    update,
                    context,
                    response["attachment_image_path"],
                    response.get("attachment_image_caption"),
                )
            if response.get("ai_unavailable"):
                return

            voice_path = await generate_voice_response(
                response["text"],
                voice=user_sessions.get_voice(user.id),
            )
            with Path(voice_path).open("rb") as audio:
                await context.bot.send_voice(message.chat_id, audio)
        except Exception as exc:
            logger.error("Error generating text-mode voice reply: %s", exc, exc_info=True)
        finally:
            cleanup_file(voice_path)
        return

    await message.reply_text(response["text"])
    if response.get("attachment_image_path"):
        await _send_attachment_image(
            update,
            context,
            response["attachment_image_path"],
            response.get("attachment_image_caption"),
        )


async def handle_voice_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None or message.voice is None:
        return

    await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)

    voice_file_path = None
    audio_response_path = None

    try:
        voice_bytes = await _download_telegram_file(context, message.voice.file_id)
        voice_file_path = await save_file_async(voice_bytes, "ogg")
        response = await route_voice_request(user.id, voice_file_path)

        if response.get("ai_unavailable"):
            await message.reply_text(response["text"])
            return

        await message.reply_text(f"Распознано:\n{response['transcription']}")

        if response.get("has_image") and response.get("image_path"):
            await message.reply_text(response["text"])
            await _send_generated_image(update, context, response)
            return

        await message.reply_text(response["text"])
        if response.get("attachment_image_path"):
            await _send_attachment_image(
                update,
                context,
                response["attachment_image_path"],
                response.get("attachment_image_caption"),
            )
        audio_response_path = response.get("voice_path")
        if audio_response_path:
            with Path(audio_response_path).open("rb") as audio:
                await context.bot.send_voice(message.chat_id, audio)
    except Exception as exc:
        logger.error("Error handling voice message: %s", exc, exc_info=True)
        await message.reply_text("Не удалось обработать голосовое сообщение.")
    finally:
        cleanup_files(voice_file_path, audio_response_path)


async def handle_photo_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None or not message.photo:
        return

    await context.bot.send_chat_action(message.chat_id, ChatAction.TYPING)

    image_path = None
    try:
        photo = message.photo[-1]
        photo_bytes = await _download_telegram_file(context, photo.file_id)
        image_path = await save_file_async(photo_bytes, "jpg")
        response = await route_image_request(
            user_id=user.id,
            image_path=image_path,
            caption=message.caption,
        )
        await message.reply_text(response["text"])
        if response.get("attachment_image_path"):
            await _send_attachment_image(
                update,
                context,
                response["attachment_image_path"],
                response.get("attachment_image_caption"),
            )
    except Exception as exc:
        logger.error("Error handling photo message: %s", exc, exc_info=True)
        await message.reply_text("Не удалось обработать изображение.")
    finally:
        cleanup_file(image_path)


async def handle_document_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    message = _require_message(update)
    user = update.effective_user
    if message is None or user is None or message.document is None:
        return

    document = message.document

    if is_image_document(document):
        image_path = None
        try:
            image_bytes = await _download_telegram_file(context, document.file_id)
            suffix = _document_suffix(document).lstrip(".") or "jpg"
            image_path = await save_file_async(image_bytes, suffix)
            response = await route_image_request(
                user_id=user.id,
                image_path=image_path,
                caption=message.caption,
            )
            await message.reply_text(response["text"])
            if response.get("attachment_image_path"):
                await _send_attachment_image(
                    update,
                    context,
                    response["attachment_image_path"],
                    response.get("attachment_image_caption"),
                )
        finally:
            cleanup_file(image_path)
        return

    if is_knowledge_upload(document):
        await process_document_upload(update, context, document)
        return

    await message.reply_text(
        f"Файл {document.file_name} не поддерживается для базы знаний."
    )


async def handle_audio_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    del context

    message = _require_message(update)
    if message is None:
        return

    await message.reply_text(
        "Для распознавания используйте голосовые сообщения Telegram. "
        "Аудиофайлы как документы не обрабатываются."
    )


def register_handlers(application: Application) -> None:
    global _handlers_registered

    if _handlers_registered:
        return

    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("help", cmd_help))
    application.add_handler(CommandHandler("reset", cmd_reset))
    application.add_handler(CommandHandler("stats", cmd_stats))
    application.add_handler(CommandHandler("mode", cmd_mode))
    application.add_handler(CommandHandler("voice", cmd_voice))
    application.add_handler(CommandHandler("voices", cmd_voices))
    application.add_handler(CommandHandler("image", cmd_image))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message)
    )
    application.add_handler(MessageHandler(filters.VOICE, handle_voice_message))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo_message))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document_message))
    application.add_handler(MessageHandler(filters.AUDIO, handle_audio_message))

    _handlers_registered = True
