"""Async OpenAI client wrapper used across the HR assistant."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError

from config import (
    GENERATED_IMAGES_DIR,
    GPT_MODEL,
    MAX_TOKENS,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    TEMPERATURE,
    TTS_MODEL,
    USE_PROXYAPI,
    VISION_MODEL,
    WHISPER_MODEL,
)
from utils.logging import logger


class OpenAIClient:
    """Async client for text, vision, transcription, and speech."""

    def __init__(self):
        self.client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        if USE_PROXYAPI:
            logger.info("OpenAI client initialized with proxy base URL: %s", OPENAI_BASE_URL)
        else:
            logger.info("OpenAI client initialized with direct API")

    async def generate_text_response(
        self,
        messages: List[Dict[str, str]],
        model: str = GPT_MODEL,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
    ) -> str:
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        result = response.choices[0].message.content or ""
        logger.info("Generated text response: %s characters", len(result))
        return result

    async def analyze_image(
        self,
        image_url: str,
        prompt: str,
        model: str = VISION_MODEL,
        max_tokens: int = MAX_TOKENS,
    ) -> str:
        response = await self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=max_tokens,
        )
        result = response.choices[0].message.content or ""
        logger.info("Image analyzed: %s characters", len(result))
        return result

    async def transcribe_audio(
        self,
        audio_file_path: Path,
        model: str = WHISPER_MODEL,
    ) -> str:
        with open(audio_file_path, "rb") as audio_file:
            response = await self.client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                response_format="text",
            )
        logger.info("Audio transcribed: %s characters", len(response))
        return response

    async def generate_speech(
        self,
        text: str,
        voice: str,
        model: str = TTS_MODEL,
        output_path: Optional[Path] = None,
    ) -> Path:
        response = await self.client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
        )

        if output_path is None:
            output_path = GENERATED_IMAGES_DIR.parent / f"tts_{uuid.uuid4()}.mp3"

        response.stream_to_file(str(output_path))
        logger.info("Speech generated: %s", output_path)
        return output_path


def is_openai_temporary_failure(exc: Exception) -> bool:
    """Return True for transient or quota-related OpenAI failures."""
    return isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError))


def is_openai_quota_error(exc: Exception) -> bool:
    """Return True when the OpenAI account quota is exhausted."""
    if not isinstance(exc, RateLimitError):
        return False

    response_body = getattr(exc, "body", None) or {}
    error_payload = response_body.get("error", {}) if isinstance(response_body, dict) else {}
    error_code = error_payload.get("code")
    return error_code == "insufficient_quota" or "quota" in str(exc).lower()


def is_openai_unavailable_error(exc: Exception) -> bool:
    """Return True when the AI backend is temporarily unavailable or misconfigured."""
    if is_openai_temporary_failure(exc) or is_openai_quota_error(exc):
        return True

    error_text = str(exc).lower()
    markers = (
        "quota",
        "insufficient_quota",
        "rate limit",
        "429",
        "model unavailable",
        "service unavailable",
        "temporarily unavailable",
        "timed out",
        "timeout",
        "connection error",
        "connection failed",
        "connection refused",
        "authentication",
        "unauthorized",
        "invalid api key",
        "incorrect api key",
    )
    return any(marker in error_text for marker in markers)


_openai_client: OpenAIClient | None = None


def get_openai_client() -> OpenAIClient:
    """Return the shared OpenAI client, creating it lazily on first use."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAIClient()
    return _openai_client


class _OpenAIClientProxy:
    """Defer client construction until the first actual OpenAI call."""

    def __getattr__(self, name: str):
        return getattr(get_openai_client(), name)


openai_client = _OpenAIClientProxy()
