"""RAG query handler for the HR assistant."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.documents import Document

from config import RAG_KNOWLEDGE_DIR, RAG_TOP_K
from rag.image_catalog import find_relevant_catalog_image
from rag.index import vector_index
from services.hr_assistant import (
    AI_UNAVAILABLE_RESPONSE,
    HR_RAG_SYSTEM_PROMPT,
    NO_CONTEXT_RESPONSE,
)
from services.openai_client import (
    is_openai_temporary_failure,
    is_openai_unavailable_error,
    openai_client,
)
from utils.logging import logger

_SEARCH_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]{3,}")
_SEARCH_STOPWORDS = {
    "это",
    "как",
    "что",
    "для",
    "или",
    "при",
    "над",
    "под",
    "про",
    "есть",
    "если",
    "когда",
    "перед",
    "после",
    "можно",
    "нужно",
    "также",
    "бот",
    "компания",
}


async def query_knowledge_base(
    query: str,
    conversation_history: Optional[List[Dict]] = None,
) -> str:
    """Backwards-compatible text-only wrapper around the RAG payload."""
    payload = await query_knowledge_base_payload(query, conversation_history)
    return payload["text"]


async def query_knowledge_base_payload(
    query: str,
    conversation_history: Optional[List[Dict]] = None,
) -> Dict:
    """Query the knowledge base and return both text and a related image, if any."""
    try:
        logger.debug("Searching knowledge base for: %s", query)
        results = await _search_knowledge_documents(query)

        if not results:
            logger.info("No relevant documents found for query")
            return {
                "text": NO_CONTEXT_RESPONSE,
                "attachment_image_path": None,
                "attachment_image_caption": None,
            }

        context = _prepare_context(results)
        try:
            response_text = await _generate_rag_response(
                query=query,
                context=context,
                conversation_history=conversation_history,
            )
            ai_unavailable = False
        except Exception as exc:
            logger.warning(
                "RAG generation unavailable, returning context fallback: %s",
                exc,
            )
            response_text = _build_ai_unavailable_fallback(results)
            ai_unavailable = True

        image_match = (
            None
            if ai_unavailable
            else find_relevant_catalog_image(results, query, response_text)
        )
        return {
            "text": response_text,
            "attachment_image_path": image_match.get("image_path") if image_match else None,
            "attachment_image_caption": image_match.get("caption") if image_match else None,
            "ai_unavailable": ai_unavailable,
        }
    except Exception as exc:
        logger.error("Error querying knowledge base: %s", exc, exc_info=True)
        if is_openai_unavailable_error(exc):
            return {
                "text": AI_UNAVAILABLE_RESPONSE,
                "attachment_image_path": None,
                "attachment_image_caption": None,
                "ai_unavailable": True,
            }
        return {
            "text": NO_CONTEXT_RESPONSE,
            "attachment_image_path": None,
            "attachment_image_caption": None,
            "ai_unavailable": False,
        }


async def _search_knowledge_documents(query: str) -> List[tuple]:
    """Search via vector index first and fall back to keyword search when needed."""
    try:
        results = await asyncio.to_thread(
            vector_index.similarity_search_with_score,
            query,
            RAG_TOP_K,
        )
        if results:
            return results
    except Exception as exc:
        logger.warning("Vector search failed, using keyword fallback: %s", exc)

    return await asyncio.to_thread(_keyword_search, query, RAG_TOP_K)


def _keyword_search(query: str, k: int) -> List[tuple]:
    """Fallback lexical search for cases when embeddings are unavailable."""
    query_tokens = _search_tokens(query)
    if not query_tokens:
        return []

    results = []
    for file_path in sorted(RAG_KNOWLEDGE_DIR.glob("*.txt")):
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            logger.warning("Skipping keyword search file %s: %s", file_path.name, exc)
            continue

        score = _keyword_score(query_tokens, content)
        if score <= 0:
            continue

        results.append(
            (
                Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "file_path": str(file_path),
                    },
                ),
                score,
            )
        )

    results.sort(key=lambda item: item[1], reverse=True)
    return results[:k]


def _search_tokens(text: str) -> List[str]:
    tokens = []
    for token in _SEARCH_WORD_RE.findall(text.lower()):
        if token in _SEARCH_STOPWORDS or token.isdigit():
            continue
        if token not in tokens:
            tokens.append(token)
    return tokens


def _keyword_score(query_tokens: List[str], text: str) -> int:
    haystack = text.lower()
    score = 0
    for token in query_tokens:
        if token in haystack:
            score += 10
        if f"{token} " in haystack or f" {token}" in haystack:
            score += 2
    return score


def _prepare_context(results: List[tuple]) -> str:
    """Prepare a readable context block from search results."""
    context_parts = []

    for index, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "Unknown source")
        page_url = doc.metadata.get("page_url")
        sheet_name = doc.metadata.get("sheet_name")
        content = doc.page_content.strip()

        source_line = f"[Источник {index}: {source}; score={score}]"
        if sheet_name:
            source_line += f"\nЛист: {sheet_name}"
        if page_url:
            source_line += f"\nURL: {page_url}"

        context_parts.append(f"{source_line}\n{content}\n")

    return "\n".join(context_parts)


def _result_sources(results: List[tuple]) -> List[str]:
    sources: List[str] = []
    for doc, _score in results[:3]:
        source = doc.metadata.get("source", "Unknown source")
        page_url = doc.metadata.get("page_url")
        source_label = f"{source} ({page_url})" if page_url else source
        if source_label not in sources:
            sources.append(source_label)
    return sources


def _build_ai_unavailable_fallback(results: List[tuple]) -> str:
    """Return the short AI-unavailable message and log the relevant sources."""
    sources = _result_sources(results)
    if sources:
        logger.info("Relevant sources: %s", " | ".join(sources))
    else:
        logger.info("Relevant sources: none")
    return AI_UNAVAILABLE_RESPONSE


async def _generate_rag_response(
    query: str,
    context: str,
    conversation_history: Optional[List[Dict]] = None,
) -> str:
    """Generate a grounded HR response."""
    messages = [
        {
            "role": "system",
            "content": HR_RAG_SYSTEM_PROMPT.replace("{context}", context),
        }
    ]

    if conversation_history:
        messages.extend(conversation_history[-6:])

    messages.append({"role": "user", "content": query})

    try:
        return await openai_client.generate_text_response(
            messages,
            temperature=0.1,
        )
    except Exception as exc:
        if is_openai_temporary_failure(exc):
            raise
        raise


async def add_document_to_knowledge_base(file_path: str) -> dict:
    """Add a document to the knowledge base."""
    try:
        from rag.loader import document_loader

        path = Path(file_path)
        documents = document_loader.load_document(path)
        vector_index.add_documents(documents)

        logger.info("Added %s to knowledge base", path.name)
        return {
            "success": True,
            "file": path.name,
            "chunks": len(documents),
            "message": f"Документ {path.name} успешно добавлен ({len(documents)} фрагментов)",
        }

    except Exception as exc:
        logger.error("Error adding document to knowledge base: %s", exc, exc_info=True)
        return {
            "success": False,
            "error": str(exc),
            "message": f"Ошибка при добавлении документа: {exc}",
        }


def get_knowledge_base_stats() -> dict:
    """Return vector index statistics."""
    return vector_index.get_stats()
