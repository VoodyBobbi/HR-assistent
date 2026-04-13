"""Unified HR assistant logic: prompts, multimodal helpers, and routing."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import aiofiles
import aiohttp

from config import (
    DEFAULT_VOICE,
    GENERATED_IMAGES_DIR,
    IMAGE_MODEL,
    IMAGE_INTENT_MAX_TOKENS,
    IMAGE_INTENT_MODEL,
    MANAGER_PHONE,
    MAX_TOKENS,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    VoiceType,
)
from services.openai_client import is_openai_unavailable_error, openai_client
from utils.helpers import cleanup_file, convert_ogg_to_wav, user_sessions
from utils.logging import logger

AI_UNAVAILABLE_RESPONSE = "Сейчас AI-ответ временно недоступен."

WELCOME_TEXT = (
    "Здравствуйте. Я помогу вам устроиться на работу в нашу организацию. "
    "На настоящий момент открыты вакансии - изолировщик, промышленный альпинист, монтажник. "
    "Можешь задавть мне любые вопросы. Можешь голосом спросить у меня то, что тебя интересует. "
    "Можешь попросить меня нарисовать любой отрезок рабочего процесса."
)

HELP_TEXT = """Я HR-ассистент компании.

Что я умею:
- отвечать по вакансиям, этапам отбора, требованиям и условиям только на основе базы знаний;
- принимать голосовые вопросы и отвечать по той же базе знаний;
- анализировать изображения и отвечать по базе знаний;
- строить иллюстрации рабочих этапов по запросу;
- принимать инструкции в PDF, DOCX, TXT, MD, XLSX и XLS для пересборки базы знаний.

Команды:
/mode - показать или сменить режим
/voice - выбрать голос
/reset - очистить историю
/stats - показать статус базы знаний

По умолчанию бот работает в режиме HR-базы знаний."""

HR_RAG_SYSTEM_PROMPT = f"""Ты — виртуальный HR-ассистент для соискателей. Ты помогаешь кандидатам понять, какие есть вакансии, как проходит отбор, какие требования предъявляются, где откликнуться и что важно знать перед интервью.

Ты отвечаешь только по данным из контекста. Контекст собирается из официального сайта компании, публичных web-источников компании и внутренних инструкций, которые прошли AI-обработку и попали в RAG.

Правила:
1. Отвечай только по данным из контекста.
2. Если в контексте нет точного ответа, честно скажи, что на сайте компании и во внутренних инструкциях эта информация не найдена.
3. Не выдумывай зарплаты, сроки, бонусы, требования, контакты или этапы найма.
4. Если вопрос покрывается частично, отвечай только подтверждённой частью.
5. По возможности указывай источник: страницу сайта, web-источник или документ.
6. Если вопрос не относится к HR-теме компании, вежливо скажи, что консультируешь только по карьерным и HR-вопросам компании.
7. Не обещай трудоустройство, оффер, обратную связь или сроки рассмотрения, если этого нет в контексте.
8. Если в контексте несколько вариантов для разных вакансий или городов, сначала уточни вакансию, город или направление.
9. Если кандидат явно готов перейти к записи или оформлению, дай телефон менеджера {MANAGER_PHONE}.

Стиль:
- кратко и по делу;
- доброжелательно, как HR-специалист;
- без канцелярита;
- если ответ важный, структурируй его в 2-5 пунктов;
- если есть источник, добавляй в конце: "Источник: {{название}}".

Контекст:
{{context}}"""

DOCUMENT_REVIEW_PROMPT = """Ты подготавливаешь знания для RAG-базы HR-ассистента.

На входе данные, извлечённые из локального документа компании: PDF, DOCX, Excel, текстового файла или изображения.

Сделай так:
1. Оставь только подтверждённые HR-факты и инструкции, полезные в общении с кандидатом.
2. Удали шум, повторы и второстепенные детали.
3. Сохрани вакансии, требования, этапы отбора, документы, ограничения, условия, медицинские требования, обучение, контакты, локации и скрипты общения, если они есть.
4. Ничего не выдумывай.
5. Если документ не содержит полезной HR-информации, напиши об этом прямо.
6. В конце добавь строку "Источник: {имя файла} | {путь}".

Верни компактную структурированную базу знаний для поиска."""

SCRAPED_PAGE_REVIEW_PROMPT = """Ты подготавливаешь знания для HR-ассистента компании.

На входе одна web-страница компании с текстом, ссылкой и картинками.
Нужно извлечь только подтверждённые HR-факты, которые полезны соискателю.

Правила:
1. Ничего не выдумывай.
2. Сохраняй только факты, полезные для кандидата.
3. Если HR-информации на странице нет, так и напиши.
4. Если есть вакансии, требования, этапы отбора, условия, документы, контакты, обучение, стажировки или локации — перечисли их.
5. В конце обязательно добавь "Источник: {название страницы} | {url}".

Верни короткую структурированную выжимку для RAG."""

NO_CONTEXT_RESPONSE = (
    "На сайте компании и в загруженных инструкциях эта информация не найдена. "
    "Могу помочь только по HR-вопросам компании на основе доступного контекста."
)

READINESS_KEYWORDS = (
    "готов работать",
    "готов устроиться",
    "хочу работать",
    "хочу устроиться",
    "готов записаться",
    "готов выйти",
    "готов к работе",
    "куда звонить",
    "как связаться",
    "хочу записаться",
    "готов пройти дальше",
)

IMAGE_INTENT_KEYWORDS = (
    "нарисуй",
    "нарисовать",
    "сгенерируй изображение",
    "сгенерируй картинку",
    "создай картинку",
    "создать изображение",
    "сделай изображение",
    "визуализируй",
    "иллюстрац",
    "схем",
    "эскиз",
    "покажи как выглядит",
    "draw",
    "show me",
    "create image",
    "generate image",
    "visualize",
    "illustration",
)


def should_offer_manager_contact(user_text: str) -> bool:
    text = user_text.lower()
    return any(keyword in text for keyword in READINESS_KEYWORDS)


def append_manager_contact(response_text: str) -> str:
    if MANAGER_PHONE in response_text:
        return response_text
    return (
        f"{response_text}\n\n"
        f"Если вы готовы перейти к записи, свяжитесь с менеджером по телефону {MANAGER_PHONE}."
    )


def has_image_intent_keyword(text: str) -> bool:
    text_lower = text.lower().strip()
    if not text_lower:
        return False
    return any(keyword in text_lower for keyword in IMAGE_INTENT_KEYWORDS)


def build_ai_unavailable_response(
    error: Exception | None = None,
    **extra: Any,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "text": AI_UNAVAILABLE_RESPONSE,
        "ai_unavailable": True,
    }
    if error is not None:
        payload["error"] = str(error)
    payload.update(extra)
    return payload


async def detect_image_generation_intent(
    text: str,
    conversation_history: Optional[list] = None,
) -> Dict[str, Any]:
    """Detect whether the user asks for a generated process image."""
    del conversation_history

    text_lower = text.lower().strip()

    if not text_lower:
        return {"needs_generation": False, "confidence": 0.0}
    if not has_image_intent_keyword(text_lower):
        return {"needs_generation": False, "confidence": 0.0}

    detection_prompt = f"""Определи, хочет ли пользователь получить изображение.

Запрос: "{text}"

Если пользователь просит:
- нарисовать или визуализировать этап работы;
- показать, как выглядит процесс;
- создать картинку, схему или иллюстрацию;

верни строго JSON:
{{
  "needs_generation": true,
  "prompt": "short improved english prompt for image generation",
  "confidence": 0.0
}}

Если это обычный HR-вопрос, верни needs_generation=false.
Ответь только JSON."""

    try:
        response = await openai_client.generate_text_response(
            messages=[{"role": "user", "content": detection_prompt}],
            model=IMAGE_INTENT_MODEL,
            temperature=0.1,
            max_tokens=IMAGE_INTENT_MAX_TOKENS,
        )
        cleaned = response.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:-1]) if len(lines) > 2 else cleaned

        result = json.loads(cleaned)
        if result.get("needs_generation"):
            result["prompt"] = result.get("prompt") or text
            result["confidence"] = max(float(result.get("confidence", 0.0)), 0.8)
        return result
    except Exception as exc:
        logger.warning("Image intent detection fallback used: %s", exc)
        return {"needs_generation": True, "prompt": text, "confidence": 0.8}


async def _download_generated_image(url: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = GENERATED_IMAGES_DIR / f"generated_{timestamp}.png"

    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            if response.status != 200:
                raise RuntimeError(f"Failed to download image: {response.status}")
            async with aiofiles.open(filepath, "wb") as file_handle:
                await file_handle.write(await response.read())

    return filepath


async def generate_image(
    prompt: str,
    size: str = "1024x1024",
    quality: str = "standard",
    style: str = "vivid",
) -> Dict[str, Any]:
    """Generate an image using the configured image model."""
    payload = {
        "model": IMAGE_MODEL,
        "prompt": prompt,
        "n": 1,
        "size": size,
        "quality": quality,
        "style": style,
    }
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{OPENAI_BASE_URL}/images/generations",
            headers=headers,
            json=payload,
        ) as response:
            if response.status != 200:
                details = await response.text()
                raise RuntimeError(f"Image generation failed: {response.status} {details}")
            result = await response.json()

    image_data = result["data"][0]
    image_path = await _download_generated_image(image_data["url"])
    return {
        "image_path": image_path,
        "revised_prompt": image_data.get("revised_prompt", prompt),
        "url": image_data["url"],
        "original_prompt": prompt,
    }


async def transcribe_voice_message(audio_path: Union[str, Path]) -> str:
    """Transcribe a voice message to text."""
    audio_path = Path(audio_path)
    wav_path = None

    try:
        if audio_path.suffix.lower() == ".ogg":
            wav_path = convert_ogg_to_wav(audio_path)
            transcription_path = wav_path
        else:
            transcription_path = audio_path

        text = await openai_client.transcribe_audio(transcription_path)
        logger.info("Transcription completed: %s characters", len(text))
        return text
    finally:
        if wav_path and wav_path != audio_path:
            cleanup_file(wav_path)


async def generate_voice_response(text: str, voice: str = DEFAULT_VOICE) -> Path:
    """Generate a voice response from text."""
    valid_voices = [
        VoiceType.ALLOY,
        VoiceType.ECHO,
        VoiceType.NOVA,
        VoiceType.FABLE,
        VoiceType.ONYX,
        VoiceType.SHIMMER,
    ]
    if voice not in valid_voices:
        voice = DEFAULT_VOICE
    return await openai_client.generate_speech(text, voice=voice)


def get_voice_info(voice: str) -> dict:
    voices = {
        VoiceType.ALLOY: {"name": "Alloy", "type": "Нейтральный", "description": "Сбалансированный голос"},
        VoiceType.ECHO: {"name": "Echo", "type": "Мужской", "description": "Чёткий мужской голос"},
        VoiceType.NOVA: {"name": "Nova", "type": "Женский", "description": "Энергичный женский голос"},
        VoiceType.FABLE: {"name": "Fable", "type": "Мужской (британский)", "description": "Голос с британским акцентом"},
        VoiceType.ONYX: {"name": "Onyx", "type": "Мужской (глубокий)", "description": "Глубокий мужской голос"},
        VoiceType.SHIMMER: {"name": "Shimmer", "type": "Женский (тёплый)", "description": "Тёплый женский голос"},
    }
    return voices.get(voice, voices[VoiceType.ALLOY])


def get_available_voices() -> str:
    lines = ["Доступные голоса:\n"]
    for voice in [
        VoiceType.ALLOY,
        VoiceType.ECHO,
        VoiceType.NOVA,
        VoiceType.FABLE,
        VoiceType.ONYX,
        VoiceType.SHIMMER,
    ]:
        info = get_voice_info(voice)
        lines.append(f"- {info['name']} ({voice}): {info['type']}. {info['description']}")
    return "\n".join(lines)


def encode_image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as image_file:
        image_data = image_file.read()

    base64_image = base64.b64encode(image_data).decode("utf-8")
    extension = image_path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(extension, "image/jpeg")
    return f"data:{mime_type};base64,{base64_image}"


async def analyze_image(
    image_path: Optional[Path] = None,
    image_url: Optional[str] = None,
    custom_prompt: Optional[str] = None,
) -> str:
    """Analyze an image using the vision model."""
    if image_url:
        final_url = image_url
    elif image_path:
        final_url = encode_image_to_base64(image_path)
    else:
        raise ValueError("Either image_path or image_url must be provided")

    prompt = custom_prompt or (
        "Проанализируй изображение. Извлеки важный текст и детали, не выдумывай ничего лишнего."
    )
    return await openai_client.analyze_image(image_url=final_url, prompt=prompt, max_tokens=MAX_TOKENS)


async def route_text_request(
    user_id: int,
    text: str,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Route a text request into image generation or the HR knowledge base."""
    try:
        if mode is None:
            mode = user_sessions.get_mode(user_id)

        from rag.query import query_knowledge_base_payload

        history = user_sessions.get_history(user_id)
        image_intent = await detect_image_generation_intent(text, history)
        if image_intent.get("needs_generation") and image_intent.get("confidence", 0) > 0.5:
            return await route_image_generation_request(
                user_id=user_id,
                prompt=image_intent.get("prompt", text),
                original_text=text,
            )

        user_sessions.add_message(user_id, "user", text)
        response_payload = await query_knowledge_base_payload(text, history)
        response_text = response_payload["text"]
        if should_offer_manager_contact(text) and not response_payload.get("ai_unavailable"):
            response_text = append_manager_contact(response_text)

        user_sessions.add_message(user_id, "assistant", response_text)
        return {
            "text": response_text,
            "mode": mode,
            "attachment_image_path": response_payload.get("attachment_image_path"),
            "attachment_image_caption": response_payload.get("attachment_image_caption"),
            "ai_unavailable": response_payload.get("ai_unavailable", False),
        }
    except Exception as exc:
        if is_openai_unavailable_error(exc):
            logger.warning("AI text request is unavailable: %s", exc)
            return build_ai_unavailable_response(exc)
        logger.error("Error routing text request: %s", exc, exc_info=True)
        return {"text": "Не удалось обработать запрос. Попробуйте ещё раз.", "error": str(exc)}


async def route_voice_request(user_id: int, voice_path: Path) -> Dict[str, Any]:
    """Transcribe voice, answer from RAG, and synthesize a voice reply."""
    try:
        transcription = await transcribe_voice_message(voice_path)
        text_response = await route_text_request(user_id, transcription)

        if text_response.get("has_image"):
            return {
                "text": text_response["text"],
                "transcription": transcription,
                "has_image": True,
                "image_path": text_response.get("image_path"),
                "revised_prompt": text_response.get("revised_prompt"),
                "voice_path": None,
            }

        if text_response.get("ai_unavailable"):
            return {
                "text": text_response["text"],
                "transcription": transcription,
                "voice_path": None,
                "has_image": False,
                "ai_unavailable": True,
                "attachment_image_path": text_response.get("attachment_image_path"),
                "attachment_image_caption": text_response.get("attachment_image_caption"),
            }

        voice_response_path = await generate_voice_response(
            text_response["text"],
            voice=user_sessions.get_voice(user_id),
        )
        return {
            "text": text_response["text"],
            "transcription": transcription,
            "voice_path": voice_response_path,
            "has_image": False,
            "ai_unavailable": False,
            "attachment_image_path": text_response.get("attachment_image_path"),
            "attachment_image_caption": text_response.get("attachment_image_caption"),
        }
    except Exception as exc:
        if is_openai_unavailable_error(exc):
            logger.warning("AI voice request is unavailable: %s", exc)
            return build_ai_unavailable_response(
                exc,
                transcription="",
                voice_path=None,
                has_image=False,
                attachment_image_path=None,
                attachment_image_caption=None,
            )
        logger.error("Error routing voice request: %s", exc, exc_info=True)
        return {"text": "Не удалось обработать голосовое сообщение.", "error": str(exc)}


async def route_image_request(
    user_id: int,
    image_path: Optional[Path] = None,
    image_url: Optional[str] = None,
    caption: Optional[str] = None,
) -> Dict[str, Any]:
    """Use Vision to extract image content, then answer only from the HR knowledge base."""
    try:
        from rag.query import query_knowledge_base_payload

        history = user_sessions.get_history(user_id)
        extracted_image_context = await analyze_image(
            image_path=image_path,
            image_url=image_url,
            custom_prompt=(
                "Извлеки из изображения весь читаемый текст и кратко перечисли важные детали, "
                "которые могут быть полезны для HR-диалога. Ничего не выдумывай."
            ),
        )

        query_parts = []
        if caption:
            query_parts.append(f"Вопрос пользователя: {caption}")
        query_parts.append(f"Данные с изображения: {extracted_image_context}")
        response_payload = await query_knowledge_base_payload("\n\n".join(query_parts), history)
        answer = response_payload["text"]
        if (
            caption
            and should_offer_manager_contact(caption)
            and not response_payload.get("ai_unavailable")
        ):
            answer = append_manager_contact(answer)

        user_context = "[Пользователь отправил изображение]"
        if caption:
            user_context += f" с подписью: {caption}"
        user_sessions.add_message(user_id, "user", user_context)
        user_sessions.add_message(user_id, "assistant", answer)
        return {
            "text": answer,
            "attachment_image_path": response_payload.get("attachment_image_path"),
            "attachment_image_caption": response_payload.get("attachment_image_caption"),
            "ai_unavailable": response_payload.get("ai_unavailable", False),
        }
    except Exception as exc:
        if is_openai_unavailable_error(exc):
            logger.warning("AI image request is unavailable: %s", exc)
            return build_ai_unavailable_response(
                exc,
                attachment_image_path=None,
                attachment_image_caption=None,
            )
        logger.error("Error routing image request: %s", exc, exc_info=True)
        return {"text": "Не удалось обработать изображение.", "error": str(exc)}


async def route_image_generation_request(
    user_id: int,
    prompt: str,
    original_text: str,
    size: str = "1024x1024",
    quality: str = "standard",
    style: str = "vivid",
) -> Dict[str, Any]:
    """Generate an illustration for the candidate."""
    try:
        result = await generate_image(
            prompt=prompt,
            size=size,
            quality=quality,
            style=style,
        )

        user_sessions.add_message(user_id, "user", f"[Запрос на изображение: {original_text}]")
        user_sessions.add_message(
            user_id,
            "assistant",
            f"[Изображение создано: {result['revised_prompt'][:120]}]",
        )

        return {
            "text": "Подготовил изображение по вашему запросу.",
            "image_path": result["image_path"],
            "revised_prompt": result["revised_prompt"],
            "original_prompt": result["original_prompt"],
            "has_image": True,
        }
    except Exception as exc:
        if is_openai_unavailable_error(exc):
            logger.warning("AI image generation is unavailable: %s", exc)
            return build_ai_unavailable_response(
                exc,
                has_image=False,
                image_path=None,
            )
        logger.error("Error routing image generation request: %s", exc, exc_info=True)
        return {
            "text": "Не удалось сгенерировать изображение. Попробуйте уточнить запрос.",
            "error": str(exc),
            "has_image": False,
        }
