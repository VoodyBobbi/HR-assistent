"""Catalog and retrieval helpers for knowledge-base images."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from config import RAG_IMAGE_CATALOG_FILE
from utils.logging import logger

_WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]{3,}")
_STOPWORDS = {
    "для",
    "или",
    "как",
    "что",
    "это",
    "эта",
    "эти",
    "при",
    "под",
    "над",
    "без",
    "про",
    "его",
    "ее",
    "ещё",
    "еще",
    "мой",
    "твои",
    "ваши",
    "наши",
    "они",
    "она",
    "оно",
    "есть",
    "если",
    "когда",
    "после",
    "перед",
    "надо",
    "нужно",
    "можно",
    "может",
    "бот",
    "ответ",
    "фото",
    "image",
    "images",
    "with",
    "from",
    "this",
    "that",
    "have",
    "your",
}


def _normalize_text(value: str, max_length: int = 2500) -> str:
    compact = " ".join(value.split())
    return compact[:max_length]


def extract_keywords(value: str) -> List[str]:
    """Extract a stable keyword list from free-form text."""
    tokens = [
        token.lower()
        for token in _WORD_RE.findall(value)
        if token.lower() not in _STOPWORDS and not token.isdigit()
    ]
    seen = set()
    keywords = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        keywords.append(token)
    return keywords


def build_catalog_entry(
    *,
    knowledge_key: str,
    image_path: str | Path,
    source_name: str,
    source_type: str,
    search_text: str,
    title: str | None = None,
    page_url: str | None = None,
    alt_text: str | None = None,
) -> Dict | None:
    """Create a serializable image catalog entry."""
    resolved_path = Path(image_path)
    if not resolved_path.exists():
        return None

    searchable = _normalize_text(
        "\n".join(
            filter(
                None,
                [
                    title or "",
                    source_name,
                    alt_text or "",
                    search_text,
                ],
            )
        )
    )
    keywords = extract_keywords(searchable)
    if not keywords:
        keywords = extract_keywords(source_name)

    return {
        "knowledge_key": knowledge_key,
        "image_path": str(resolved_path),
        "source_name": source_name,
        "source_type": source_type,
        "title": title or source_name,
        "page_url": page_url,
        "alt_text": alt_text or "",
        "search_text": searchable,
        "keywords": keywords,
    }


def save_image_catalog(entries: Iterable[Dict]) -> None:
    """Persist the image catalog to disk."""
    payload = list(entries)
    RAG_IMAGE_CATALOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    RAG_IMAGE_CATALOG_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_image_catalog() -> List[Dict]:
    """Load image metadata built during knowledge-base refresh."""
    if not RAG_IMAGE_CATALOG_FILE.exists():
        return []

    try:
        payload = json.loads(RAG_IMAGE_CATALOG_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read image catalog: %s", exc)
        return []

    if not isinstance(payload, list):
        return []
    return payload


def find_relevant_catalog_image(
    results: Sequence[tuple],
    query: str,
    response_text: str,
) -> Dict | None:
    """Pick the most relevant stored image for retrieved knowledge documents."""
    catalog = load_image_catalog()
    if not catalog or not results:
        return None

    knowledge_keys = set()
    for document, _score in results:
        source_name = document.metadata.get("source")
        file_path = document.metadata.get("file_path")
        if source_name:
            knowledge_keys.add(str(source_name))
        if file_path:
            knowledge_keys.add(Path(str(file_path)).name)

    if not knowledge_keys:
        return None

    query_keywords = set(extract_keywords(f"{query}\n{response_text}"))
    best_entry = None
    best_score = 0

    for entry in catalog:
        if entry.get("knowledge_key") not in knowledge_keys:
            continue

        image_path = Path(entry.get("image_path", ""))
        if not image_path.exists():
            continue

        entry_keywords = set(entry.get("keywords", []))
        overlap = query_keywords & entry_keywords
        if not overlap:
            continue

        score = len(overlap) * 10
        if entry.get("source_type") == "local_document_image":
            score += 2
        if entry.get("alt_text"):
            score += 1

        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None:
        return None

    return {
        "image_path": best_entry["image_path"],
        "caption": _build_caption(best_entry),
    }


def _build_caption(entry: Dict) -> str:
    title = entry.get("title") or entry.get("source_name") or "Изображение"
    source_name = entry.get("source_name") or "База знаний"
    caption = f"{title}\nИсточник: {source_name}"
    page_url = entry.get("page_url")
    if page_url:
        caption += f"\n{page_url}"
    return caption[:1024]
