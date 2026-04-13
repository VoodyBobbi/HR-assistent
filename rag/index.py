"""Vector index for the HR knowledge base."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

from config import OPENAI_API_KEY, OPENAI_BASE_URL, RAG_DB_DIR, RAG_KNOWLEDGE_DIR
from rag.loader import document_loader
from utils.logging import logger


class VectorIndex:
    """Manage embeddings and similarity search with Chroma."""

    def __init__(self, persist_directory: Optional[Path] = None):
        self.persist_directory = Path(persist_directory or RAG_DB_DIR)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._operation_lock = threading.RLock()
        self.embeddings = OpenAIEmbeddings(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
        )
        self.vectorstore = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self.embeddings,
        )

    def add_documents(self, documents: List) -> None:
        if not documents:
            logger.warning("No documents to add")
            return
        with self._operation_lock:
            self.vectorstore.add_documents(documents)
        logger.info("Added %s documents to vector store", len(documents))

    def similarity_search(self, query: str, k: int = 3) -> List:
        with self._operation_lock:
            results = self.vectorstore.similarity_search(query, k=k)
        logger.debug("Found %s similar documents", len(results))
        return results

    def similarity_search_with_score(self, query: str, k: int = 3) -> List[tuple]:
        with self._operation_lock:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
        logger.debug("Found %s similar documents with scores", len(results))
        return results

    def index_documents_directory(
        self,
        directory: Path = RAG_KNOWLEDGE_DIR,
        force_reindex: bool = False,
    ) -> int:
        if force_reindex:
            logger.info("Clearing existing index")
            self.clear_index()

        documents = document_loader.load_directory(directory)
        if not documents:
            logger.warning("No documents found to index")
            return 0

        self.add_documents(documents)
        logger.info("Indexed %s document chunks", len(documents))
        return len(documents)

    def clear_index(self) -> None:
        with self._operation_lock:
            current_vectorstore = self.vectorstore
            self.vectorstore = None
            if current_vectorstore is not None:
                try:
                    current_vectorstore.delete_collection()
                except Exception as exc:
                    logger.warning("Could not delete existing Chroma collection cleanly: %s", exc)
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self.vectorstore = Chroma(
                persist_directory=str(self.persist_directory),
                embedding_function=self.embeddings,
            )
        logger.info("Vector store cleared")

    def get_stats(self) -> dict:
        try:
            with self._operation_lock:
                collection = self.vectorstore._collection
                count = collection.count()
            return {
                "total_documents": count,
                "persist_directory": str(self.persist_directory),
            }
        except Exception as exc:
            logger.error("Error getting stats: %s", exc)
            return {"error": str(exc)}


vector_index = VectorIndex()
