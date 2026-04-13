"""Tests for RAG functionality."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch

import pytest

from rag.index import VectorIndex
from rag.loader import DocumentLoader
from services.hr_assistant import AI_UNAVAILABLE_RESPONSE, NO_CONTEXT_RESPONSE


class TestDocumentLoader:
    @pytest.fixture
    def temp_documents(self, tmp_path):
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_text("Mock PDF content")

        txt_file = tmp_path / "test.txt"
        txt_file.write_text("This is a test document with some content.")

        md_file = tmp_path / "test.md"
        md_file.write_text("# Test Markdown\n\nSome content here.")

        return tmp_path

    def test_loader_initialization(self):
        loader = DocumentLoader()
        assert loader.text_splitter is not None

    def test_load_text_directly(self):
        loader = DocumentLoader()
        chunks = loader.load_text("This is a test document. " * 100, source="test")

        assert len(chunks) > 0
        assert chunks[0].metadata["source"] == "test"

    @patch("rag.loader.TextLoader")
    def test_load_txt_document(self, mock_text_loader, temp_documents):
        mock_loader_instance = Mock()
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {}
        mock_loader_instance.load.return_value = [mock_doc]
        mock_text_loader.return_value = mock_loader_instance

        loader = DocumentLoader()
        chunks = loader.load_document(temp_documents / "test.txt")
        assert len(chunks) > 0

    def test_load_directory_empty(self, tmp_path):
        loader = DocumentLoader()
        chunks = loader.load_directory(tmp_path)
        assert chunks == []

    def test_sheet_rows_to_text(self):
        result = DocumentLoader._sheet_rows_to_text(
            [
                ["Вакансия", "Изолировщик", None],
                [None, "", None],
                ["Город", "Тюмень"],
            ]
        )

        assert "Строка 1: Вакансия | Изолировщик" in result
        assert "Строка 3: Город | Тюмень" in result


class TestVectorIndex:
    @pytest.fixture
    def mock_embeddings(self):
        with patch("rag.index.OpenAIEmbeddings") as mock:
            mock_instance = Mock()
            mock_instance.embed_query = Mock(return_value=[0.1] * 1536)
            mock_instance.embed_documents = Mock(return_value=[[0.1] * 1536])
            mock.return_value = mock_instance
            yield mock

    @pytest.fixture
    def mock_chroma(self):
        with patch("rag.index.Chroma") as mock:
            mock_instance = Mock()
            mock_instance.add_documents = Mock()
            mock_instance.delete_collection = Mock()
            mock_instance.similarity_search = Mock(return_value=[])
            mock_instance.similarity_search_with_score = Mock(return_value=[])
            mock_instance._collection = Mock()
            mock_instance._collection.count = Mock(return_value=0)
            mock.return_value = mock_instance
            yield mock

    def test_vector_index_initialization(self, tmp_path, mock_embeddings, mock_chroma):
        index = VectorIndex(persist_directory=tmp_path)
        assert index.vectorstore is not None

    def test_add_documents_to_index(self, tmp_path, mock_embeddings, mock_chroma):
        index = VectorIndex(persist_directory=tmp_path)
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {"source": "test"}
        index.add_documents([mock_doc])

    def test_similarity_search(self, tmp_path, mock_embeddings, mock_chroma):
        index = VectorIndex(persist_directory=tmp_path)
        results = index.similarity_search("test query", k=3)
        assert isinstance(results, list)

    def test_get_stats(self, tmp_path, mock_embeddings, mock_chroma):
        index = VectorIndex(persist_directory=tmp_path)
        stats = index.get_stats()
        assert "total_documents" in stats or "error" in stats

    def test_clear_index_uses_delete_collection(self, tmp_path, mock_embeddings, mock_chroma):
        index = VectorIndex(persist_directory=tmp_path)
        previous_store = index.vectorstore

        index.clear_index()

        previous_store.delete_collection.assert_called_once()


class TestRAGQuery:
    @pytest.fixture
    def mock_openai_client(self):
        with patch("rag.query.openai_client") as mock:
            mock.generate_text_response = AsyncMock(
                return_value="Это ответ на основе контекста."
            )
            yield mock

    @pytest.fixture
    def mock_vector_index(self):
        with patch("rag.query.vector_index") as mock:
            mock_doc = Mock()
            mock_doc.page_content = "Это релевантный контекст из документов."
            mock_doc.metadata = {"source": "test.pdf", "file_path": "test.pdf"}
            mock.similarity_search_with_score = Mock(return_value=[(mock_doc, 0.95)])
            yield mock

    @pytest.mark.asyncio
    async def test_query_knowledge_base(self, mock_openai_client, mock_vector_index):
        from rag.query import query_knowledge_base

        response = await query_knowledge_base("Что известно о вакансии?")
        assert isinstance(response, str)
        assert len(response) > 0

    @pytest.mark.asyncio
    async def test_query_with_history(self, mock_openai_client, mock_vector_index):
        from rag.query import query_knowledge_base

        history = [
            {"role": "user", "content": "Предыдущий вопрос"},
            {"role": "assistant", "content": "Предыдущий ответ"},
        ]
        response = await query_knowledge_base("Уточняющий вопрос", history)
        assert isinstance(response, str)

    @pytest.mark.asyncio
    async def test_no_context_response(self, mock_openai_client):
        from rag.query import query_knowledge_base

        with patch("rag.query.vector_index") as mock_index, patch(
            "rag.query._keyword_search",
            return_value=[],
        ):
            mock_index.similarity_search_with_score = Mock(return_value=[])
            response = await query_knowledge_base("Какая зарплата?")

        assert response == NO_CONTEXT_RESPONSE

    @pytest.mark.asyncio
    async def test_query_returns_short_message_when_openai_unavailable(self, mock_vector_index):
        from rag.query import query_knowledge_base

        with patch(
            "rag.query.openai_client.generate_text_response",
            AsyncMock(side_effect=RuntimeError("quota exceeded")),
        ), patch("rag.query.logger.info") as info:
            response = await query_knowledge_base("Расскажите о вакансии")

        assert response == AI_UNAVAILABLE_RESPONSE
        info.assert_any_call("Relevant sources: %s", "test.pdf")

    @pytest.mark.asyncio
    async def test_query_payload_returns_attachment(self, mock_openai_client, mock_vector_index):
        from rag.query import query_knowledge_base_payload

        with patch(
            "rag.query.find_relevant_catalog_image",
            return_value={"image_path": "C:/tmp/image.jpg", "caption": "caption"},
        ):
            payload = await query_knowledge_base_payload("Покажите как выглядит объект")

        assert payload["attachment_image_path"] == "C:/tmp/image.jpg"
        assert payload["attachment_image_caption"] == "caption"

    @pytest.mark.asyncio
    async def test_query_falls_back_to_keyword_search_when_vector_search_fails(self, mock_openai_client):
        from rag.query import query_knowledge_base

        fallback_doc = Mock()
        fallback_doc.page_content = "Условия проживания в вахтовом городке."
        fallback_doc.metadata = {"source": "site__1.txt", "file_path": "site__1.txt"}

        with patch("rag.query.vector_index") as mock_index, patch(
            "rag.query._keyword_search",
            return_value=[(fallback_doc, 42)],
        ):
            mock_index.similarity_search_with_score = Mock(side_effect=RuntimeError("embeddings unavailable"))
            response = await query_knowledge_base("Где живут сотрудники?")

        assert isinstance(response, str)
        assert len(response) > 0

    def test_prepare_context(self):
        from rag.query import _prepare_context

        mock_doc1 = Mock()
        mock_doc1.page_content = "First document content"
        mock_doc1.metadata = {"source": "doc1.pdf"}

        mock_doc2 = Mock()
        mock_doc2.page_content = "Second document content"
        mock_doc2.metadata = {"source": "doc2.pdf", "page_url": "https://example.com"}

        context = _prepare_context([(mock_doc1, 0.95), (mock_doc2, 0.87)])

        assert "First document content" in context
        assert "Second document content" in context
        assert "doc2.pdf" in context
        assert "https://example.com" in context


class TestKnowledgeSync:
    def test_should_run_site_sync_when_no_state(self):
        with patch(
            "services.knowledge_sync._discover_last_site_run_at",
            return_value=None,
        ):
            from services.knowledge_sync import should_run_site_sync

            assert should_run_site_sync() is True

    def test_should_run_site_sync_when_recent(self):
        recent = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        with patch(
            "services.knowledge_sync._read_state",
            return_value={"site_last_run_at": recent},
        ):
            from services.knowledge_sync import should_run_site_sync

            assert should_run_site_sync() is False

    def test_should_run_site_sync_when_expired(self):
        old = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
        with patch(
            "services.knowledge_sync._read_state",
            return_value={"site_last_run_at": old},
        ):
            from services.knowledge_sync import should_run_site_sync

            assert should_run_site_sync() is True

    @pytest.mark.asyncio
    async def test_rebuild_preserves_existing_site_image_catalog_when_site_sync_skipped(self, tmp_path, monkeypatch):
        from services import knowledge_sync

        knowledge_dir = tmp_path / "knowledge"
        source_dir = tmp_path / "source"
        site_images_dir = tmp_path / "site_images"
        knowledge_dir.mkdir()
        source_dir.mkdir()
        site_images_dir.mkdir()
        (knowledge_dir / "site__existing.txt").write_text("existing", encoding="utf-8")

        monkeypatch.setattr(knowledge_sync, "RAG_KNOWLEDGE_DIR", knowledge_dir)
        monkeypatch.setattr(knowledge_sync, "RAG_SOURCE_EXTRACTS_DIR", source_dir)
        monkeypatch.setattr(knowledge_sync, "RAG_SITE_IMAGES_DIR", site_images_dir)
        monkeypatch.setattr(
            knowledge_sync,
            "_process_local_documents",
            AsyncMock(
                return_value={
                    "documents_manifest": [],
                    "source_documents_count": 0,
                    "image_catalog_entries": [{"source_type": "local_document_image", "image_path": "local.jpg"}],
                }
            ),
        )
        monkeypatch.setattr(knowledge_sync, "_read_state", Mock(return_value={"pages_scraped": 2}))
        monkeypatch.setattr(
            knowledge_sync,
            "_discover_last_site_run_at",
            Mock(return_value="2026-04-13T00:00:00+00:00"),
        )
        monkeypatch.setattr(knowledge_sync, "should_run_site_sync", Mock(return_value=False))
        monkeypatch.setattr(
            knowledge_sync,
            "load_image_catalog",
            Mock(return_value=[{"source_type": "site_image", "image_path": "site.jpg"}]),
        )

        save_catalog = Mock()
        monkeypatch.setattr(knowledge_sync, "save_image_catalog", save_catalog)
        monkeypatch.setattr(knowledge_sync.vector_index, "index_documents_directory", Mock(return_value=0))
        monkeypatch.setattr(knowledge_sync, "_write_state", Mock())

        await knowledge_sync.rebuild_knowledge_base()

        saved_entries = save_catalog.call_args.args[0]
        assert any(entry["source_type"] == "site_image" for entry in saved_entries)

    @pytest.mark.asyncio
    async def test_document_normalization_uses_dedicated_review_model(self, monkeypatch):
        from services import knowledge_sync

        generate = AsyncMock(return_value="normalized text")
        monkeypatch.setattr(knowledge_sync.openai_client, "generate_text_response", generate)
        monkeypatch.setattr(knowledge_sync, "KNOWLEDGE_REVIEW_MODEL", "gpt-4o-mini")
        monkeypatch.setattr(knowledge_sync, "KNOWLEDGE_REVIEW_MAX_TOKENS", 900)

        result = await knowledge_sync._normalize_document_for_knowledge(
            source_name="test.pdf",
            source_type="local_document",
            source_reference="docs/test.pdf",
            raw_text="raw text",
        )

        assert result == "normalized text"
        assert generate.await_args.kwargs["model"] == "gpt-4o-mini"
        assert generate.await_args.kwargs["max_tokens"] == 900

    @pytest.mark.asyncio
    async def test_site_page_normalization_uses_dedicated_review_model(self, monkeypatch):
        from services import knowledge_sync

        generate = AsyncMock(return_value="page summary")
        monkeypatch.setattr(knowledge_sync.openai_client, "generate_text_response", generate)
        monkeypatch.setattr(knowledge_sync, "KNOWLEDGE_REVIEW_MODEL", "gpt-4o-mini")
        monkeypatch.setattr(knowledge_sync, "KNOWLEDGE_REVIEW_MAX_TOKENS", 900)

        result = await knowledge_sync._normalize_site_page_for_knowledge(
            {"title": "Page", "url": "https://example.com", "text": "body"}
        )

        assert result == "page summary"
        assert generate.await_args.kwargs["model"] == "gpt-4o-mini"
        assert generate.await_args.kwargs["max_tokens"] == 900
