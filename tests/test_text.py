"""Tests for text routing and helper utilities."""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from services.hr_assistant import detect_image_generation_intent, has_image_intent_keyword, route_text_request
from services import openai_client as openai_client_module
from services.openai_client import OpenAIClient
from utils.helpers import UserSession, format_file_size, truncate_text


class TestTextProcessing:
    @pytest.fixture
    def mock_openai_client(self):
        with patch("services.openai_client.AsyncOpenAI") as mock:
            mock_instance = Mock()
            mock_instance.chat = Mock()
            mock_instance.chat.completions = Mock()
            mock_instance.chat.completions.create = AsyncMock(
                return_value=Mock(choices=[Mock(message=Mock(content="Test response"))])
            )
            mock.return_value = mock_instance
            yield mock

    @pytest.mark.asyncio
    async def test_generate_text_response(self, mock_openai_client):
        client = OpenAIClient()
        response = await client.generate_text_response(
            [{"role": "user", "content": "Hello"}]
        )
        assert response == "Test response"

    def test_shared_openai_client_initializes_lazily(self):
        with patch("services.openai_client.AsyncOpenAI") as async_openai:
            openai_client_module._openai_client = None

            async_openai.assert_not_called()
            _ = openai_client_module.openai_client.client

            async_openai.assert_called_once()
            assert openai_client_module._openai_client is not None

    @pytest.mark.asyncio
    async def test_route_text_request(self):
        with patch(
            "services.hr_assistant.detect_image_generation_intent",
            AsyncMock(return_value={"needs_generation": False, "confidence": 0.0}),
        ), patch(
            "rag.query.query_knowledge_base_payload",
            AsyncMock(
                return_value={
                    "text": "HR answer from knowledge base",
                    "attachment_image_path": None,
                    "attachment_image_caption": None,
                }
            ),
        ):
            response = await route_text_request(12345, "Какие вакансии открыты?")

        assert response["text"] == "HR answer from knowledge base"

    @pytest.mark.asyncio
    async def test_detect_image_generation_intent_skips_llm_without_keywords(self):
        with patch(
            "services.hr_assistant.openai_client.generate_text_response",
            AsyncMock(),
        ) as generate:
            result = await detect_image_generation_intent("Какие вакансии открыты?")

        assert result == {"needs_generation": False, "confidence": 0.0}
        generate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_detect_image_generation_intent_uses_dedicated_cheap_model(self):
        with patch(
            "services.hr_assistant.openai_client.generate_text_response",
            AsyncMock(
                return_value='{"needs_generation": true, "prompt": "draw insulation step", "confidence": 0.91}'
            ),
        ) as generate:
            with patch("services.hr_assistant.IMAGE_INTENT_MODEL", "gpt-5.4-nano"), patch(
                "services.hr_assistant.IMAGE_INTENT_MAX_TOKENS", 120
            ):
                result = await detect_image_generation_intent("Нарисуй этап изоляции")

        assert result["needs_generation"] is True
        assert result["prompt"] == "draw insulation step"
        assert generate.await_args.kwargs["model"] == "gpt-5.4-nano"
        assert generate.await_args.kwargs["max_tokens"] == 120

    @pytest.mark.asyncio
    async def test_detect_image_generation_intent_falls_back_to_keyword_flow_when_llm_fails(self):
        with patch(
            "services.hr_assistant.openai_client.generate_text_response",
            AsyncMock(side_effect=RuntimeError("model unavailable")),
        ):
            result = await detect_image_generation_intent("Сгенерируй картинку монтажа")

        assert result["needs_generation"] is True
        assert result["prompt"] == "Сгенерируй картинку монтажа"

    def test_has_image_intent_keyword(self):
        assert has_image_intent_keyword("Нарисуй схему монтажа") is True
        assert has_image_intent_keyword("Какие условия работы?") is False

    def test_user_session_history(self):
        session = UserSession()
        user_id = 12345
        session.add_message(user_id, "user", "Hello")
        session.add_message(user_id, "assistant", "Hi there")
        history = session.get_history(user_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_user_session_clear(self):
        session = UserSession()
        user_id = 12345
        session.add_message(user_id, "user", "Test message")
        session.clear_history(user_id)
        assert session.get_history(user_id) == []

    def test_user_mode_management(self):
        session = UserSession()
        user_id = 12345
        session.set_mode(user_id, "rag")
        assert session.get_mode(user_id) == "rag"

    def test_user_voice_management(self):
        session = UserSession()
        user_id = 12345
        session.set_voice(user_id, "nova")
        assert session.get_voice(user_id) == "nova"


class TestTextHelpers:
    def test_truncate_text(self):
        assert truncate_text("Hello", 10) == "Hello"
        assert truncate_text("A" * 100, 10) == "AAAAAAA..."

    def test_format_file_size(self):
        assert "B" in format_file_size(500)
        assert "KB" in format_file_size(1024)
        assert "MB" in format_file_size(1024 * 1024)
