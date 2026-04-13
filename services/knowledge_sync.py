"""Build and refresh the HR knowledge base from documents and site content."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.parse import urldefrag, urljoin, urlparse

import aiohttp

from config import (
    DOCUMENTS_DIR,
    IMAGE_EXTENSIONS,
    KNOWLEDGE_REVIEW_MAX_TOKENS,
    KNOWLEDGE_REVIEW_MODEL,
    KNOWLEDGE_SYNC_LOOP_INTERVAL_SECONDS,
    KNOWLEDGE_SOURCE_URLS,
    KNOWLEDGE_SOURCE_EXTENSIONS,
    RAG_IMAGE_CATALOG_FILE,
    RAG_KNOWLEDGE_DIR,
    RAG_SITE_IMAGES_DIR,
    RAG_SOURCE_EXTRACTS_DIR,
    RAG_STATE_FILE,
    SITE_IMAGE_DOWNLOAD_CONCURRENCY,
    SITE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS,
    SITE_SCRAPER_MAX_PAGES,
    SITE_SCRAPER_PAGE_LOAD_TIMEOUT_SECONDS,
    SITE_SCRAPER_REQUEST_DELAY_SECONDS,
    SITE_SYNC_INTERVAL_DAYS,
)
from rag.image_catalog import build_catalog_entry, load_image_catalog, save_image_catalog
from rag.index import vector_index
from services.hr_assistant import DOCUMENT_REVIEW_PROMPT, SCRAPED_PAGE_REVIEW_PROMPT, analyze_image
from services.openai_client import openai_client
from utils.logging import logger


_knowledge_sync_lock = asyncio.Lock()
_PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_UI_IMAGE_KEYWORDS = {
    "icon",
    "logo",
    "sprite",
    "favicon",
    "avatar",
    "badge",
    "button",
    "menu",
    "arrow",
    "close",
    "search",
    "comment",
    "share",
    "telegram",
    "vk",
    "youtube",
    "whatsapp",
    "social",
    "loader",
    "spinner",
    "pattern",
    "separator",
    "decor",
    "decoration",
    "thumb",
}
_PHOTO_HINT_KEYWORDS = {
    "project",
    "projects",
    "employee",
    "employees",
    "career",
    "vacancy",
    "office",
    "working",
    "team",
    "gallery",
    "photo",
    "training",
    "production",
    "service",
    "services",
    "storage",
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _slugify(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return normalized or "item"


def _normalize_url(url: str) -> str:
    cleaned, _ = urldefrag(url)
    parsed = urlparse(cleaned)
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return parsed._replace(query="", fragment="", path=path).geturl()


def _safe_int(value: object) -> int | None:
    if value is None:
        return None
    match = re.search(r"\d+", str(value))
    if not match:
        return None
    return int(match.group())


def _looks_like_ui_asset(image_url: str, image_alt: str, image_attrs: str) -> bool:
    haystack = " ".join([image_url.lower(), image_alt.lower(), image_attrs.lower()])
    return any(keyword in haystack for keyword in _UI_IMAGE_KEYWORDS)


def _looks_like_photo_asset(image_url: str, image_alt: str, image_attrs: str) -> bool:
    haystack = " ".join([image_url.lower(), image_alt.lower(), image_attrs.lower()])
    return any(keyword in haystack for keyword in _PHOTO_HINT_KEYWORDS)


def _is_probable_photo(image_tag, image_url: str) -> bool:
    parsed_path = Path(urlparse(image_url).path)
    suffix = parsed_path.suffix.lower()
    if suffix not in _PHOTO_EXTENSIONS:
        return False

    if image_url.startswith("data:"):
        return False

    image_alt = (image_tag.get("alt") or "").strip()
    image_attrs = " ".join(
        filter(
            None,
            [
                image_tag.get("class") and " ".join(image_tag.get("class")),
                image_tag.get("id"),
                image_tag.get("role"),
                image_tag.get("aria-label"),
            ],
        )
    )

    if _looks_like_ui_asset(image_url, image_alt, image_attrs):
        return False

    width = _safe_int(image_tag.get("width"))
    height = _safe_int(image_tag.get("height"))
    if width and width < 160:
        return False
    if height and height < 160:
        return False

    if width and height and (width < 240 or height < 180):
        return False

    if _looks_like_photo_asset(image_url, image_alt, image_attrs):
        return True

    if image_alt and len(image_alt) >= 8:
        return True

    if width and height and width >= 400 and height >= 250:
        return True

    return False


def _is_in_source_scope(url: str, source_url: str) -> bool:
    parsed_url = urlparse(url)
    parsed_source = urlparse(source_url)
    if parsed_url.netloc != parsed_source.netloc:
        return False

    source_path = parsed_source.path.rstrip("/") or "/"
    candidate_path = parsed_url.path.rstrip("/") or "/"
    if source_path == "/":
        return True
    return candidate_path.startswith(source_path)


def _iter_configured_source_urls() -> Iterable[str]:
    """Yield only meaningful source URLs from configuration."""
    for source_url in KNOWLEDGE_SOURCE_URLS:
        cleaned = source_url.strip()
        if not cleaned:
            continue
        if "your_public_channel" in cleaned:
            continue
        yield cleaned


def _read_state() -> Dict:
    if not RAG_STATE_FILE.exists():
        return {}

    try:
        return json.loads(RAG_STATE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read knowledge state: %s", exc)
        return {}


def _write_state(payload: Dict) -> None:
    RAG_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    RAG_STATE_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _source_files_manifest() -> List[Dict]:
    manifest = []
    for file_path in sorted(DOCUMENTS_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in KNOWLEDGE_SOURCE_EXTENSIONS:
            continue

        stats = file_path.stat()
        manifest.append(
            {
                "path": str(file_path.relative_to(DOCUMENTS_DIR)),
                "size": stats.st_size,
                "mtime": int(stats.st_mtime),
            }
        )
    return manifest


def _manifest_hash(manifest: List[Dict]) -> str:
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _discover_last_site_run_at() -> str | None:
    state = _read_state()
    last_run_at = state.get("site_last_run_at")
    if last_run_at:
        return last_run_at

    site_files = list(RAG_KNOWLEDGE_DIR.glob("site__*.txt"))
    if not site_files:
        return None

    last_mtime = max(file_path.stat().st_mtime for file_path in site_files)
    return datetime.fromtimestamp(last_mtime, tz=timezone.utc).isoformat()


def _discover_last_knowledge_build_at() -> str | None:
    state = _read_state()
    last_build_at = state.get("knowledge_last_build_at")
    if isinstance(last_build_at, str) and last_build_at.strip():
        return last_build_at
    return None


def should_run_site_sync(now: datetime | None = None) -> bool:
    now = now or _utcnow()
    last_run_at = _discover_last_site_run_at()
    if not last_run_at:
        return True

    try:
        last_run = datetime.fromisoformat(last_run_at)
    except ValueError:
        return True

    return now - last_run >= timedelta(days=SITE_SYNC_INTERVAL_DAYS)


def should_run_weekly_knowledge_refresh(now: datetime | None = None) -> bool:
    now = now or _utcnow()
    last_build_at = _discover_last_knowledge_build_at()
    if not last_build_at:
        return False

    try:
        last_build = datetime.fromisoformat(last_build_at)
    except ValueError:
        logger.warning("Could not parse knowledge_last_build_at=%s; skipping automatic refresh", last_build_at)
        return False

    return now - last_build >= timedelta(days=7)


def get_knowledge_sync_status() -> Dict[str, str]:
    state = _read_state()
    return {
        "last_knowledge_build_at": state.get("knowledge_last_build_at", "never"),
        "last_site_run_at": _discover_last_site_run_at() or "never",
        "source_documents": str(state.get("source_documents_count", 0)),
        "knowledge_files": str(state.get("knowledge_files_count", 0)),
        "knowledge_images": str(state.get("image_catalog_count", 0)),
        "pages_scraped": str(state.get("pages_scraped", 0)),
        "sources": ", ".join(
            state.get("knowledge_sources", tuple(_iter_configured_source_urls()))
        ),
    }


def _reset_directory(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def _remove_matching_files(directory: Path, prefix: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for file_path in directory.glob(f"{prefix}*.txt"):
        file_path.unlink()


def _read_text_file(file_path: Path) -> str:
    for encoding in ("utf-8", "cp1251", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="ignore")


def _extract_pdf_text(file_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def _extract_docx_text(file_path: Path) -> str:
    from docx import Document

    document = Document(str(file_path))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]

    table_lines = []
    for table in document.tables:
        for row in table.rows:
            values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if values:
                table_lines.append(" | ".join(values))

    return "\n".join(paragraphs + table_lines).strip()


def _extract_excel_text(file_path: Path) -> str:
    from rag.loader import DocumentLoader

    loader = DocumentLoader()
    documents = loader._load_excel_document(file_path)
    return "\n\n".join(doc.page_content for doc in documents).strip()


async def _extract_image_text(file_path: Path) -> str:
    prompt = (
        "Это изображение используется как внутренняя инструкция для HR-ассистента. "
        "Извлеки с него весь читаемый текст и кратко перечисли только подтвержденные факты. "
        "Ничего не выдумывай."
    )
    try:
        return await analyze_image(image_path=file_path, custom_prompt=prompt)
    except Exception as exc:
        logger.warning(
            "Could not OCR image source %s, using filename fallback: %s",
            file_path.name,
            exc,
        )
        return (
            f"Источник: {file_path.name}\n"
            "Автоматическое распознавание изображения временно недоступно."
        )


async def _extract_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return await asyncio.to_thread(_extract_pdf_text, file_path)
    if suffix in {".txt", ".md"}:
        return await asyncio.to_thread(_read_text_file, file_path)
    if suffix in {".xlsx", ".xls"}:
        return await asyncio.to_thread(_extract_excel_text, file_path)
    if suffix == ".docx":
        return await asyncio.to_thread(_extract_docx_text, file_path)
    if suffix in IMAGE_EXTENSIONS:
        return await _extract_image_text(file_path)

    raise ValueError(f"Unsupported source file: {file_path.suffix}")


async def _normalize_document_for_knowledge(
    source_name: str,
    source_type: str,
    source_reference: str,
    raw_text: str,
) -> str:
    trimmed_text = raw_text[:15000]
    try:
        return await openai_client.generate_text_response(
            messages=[
                {"role": "system", "content": DOCUMENT_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Источник: {source_name}\n"
                        f"Тип: {source_type}\n"
                        f"Ссылка/путь: {source_reference}\n\n"
                        f"Извлечённые данные:\n{trimmed_text}"
                    ),
                },
            ],
            model=KNOWLEDGE_REVIEW_MODEL,
            temperature=0.1,
            max_tokens=KNOWLEDGE_REVIEW_MAX_TOKENS,
        )
    except Exception as exc:
        logger.warning(
            "Could not normalize document %s with OpenAI, using raw fallback: %s",
            source_name,
            exc,
        )
        return (
            f"Источник: {source_name} | {source_reference}\n"
            f"Тип: {source_type}\n\n"
            f"{trimmed_text}"
        )


async def _normalize_site_page_for_knowledge(page: Dict) -> str:
    try:
        return await openai_client.generate_text_response(
            messages=[
                {"role": "system", "content": SCRAPED_PAGE_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Название страницы: {page['title']}\n"
                        f"URL: {page['url']}\n\n"
                        f"Текст страницы:\n{page['text'][:15000]}"
                    ),
                },
            ],
            model=KNOWLEDGE_REVIEW_MODEL,
            temperature=0.1,
            max_tokens=KNOWLEDGE_REVIEW_MAX_TOKENS,
        )
    except Exception as exc:
        logger.warning("AI review failed for page %s: %s", page["url"], exc)
        return (
            "На странице не удалось автоматически подготовить краткую выжимку.\n"
            f"Источник: {page['title']} | {page['url']}"
        )


async def _process_local_documents() -> Dict:
    document_manifest = _source_files_manifest()
    source_count = 0
    image_catalog_entries: List[Dict] = []

    for item in document_manifest:
        relative_path = Path(item["path"])
        file_path = DOCUMENTS_DIR / relative_path
        slug = _slugify(relative_path.as_posix())

        try:
            logger.info("Processing source document %s", relative_path)
            raw_text = await _extract_document_text(file_path)
            if not raw_text.strip():
                logger.warning("No text extracted from %s", relative_path)
                continue

            raw_snapshot_path = RAG_SOURCE_EXTRACTS_DIR / f"doc__{slug}.txt"
            raw_snapshot_path.write_text(
                (
                    f"Источник: {relative_path.as_posix()}\n"
                    f"Тип: local_document\n\n"
                    f"{raw_text}"
                ),
                encoding="utf-8",
            )

            knowledge_text = await _normalize_document_for_knowledge(
                source_name=relative_path.name,
                source_type="local_document",
                source_reference=relative_path.as_posix(),
                raw_text=raw_text,
            )
            knowledge_path = RAG_KNOWLEDGE_DIR / f"doc__{slug}.txt"
            knowledge_path.write_text(knowledge_text, encoding="utf-8")

            if file_path.suffix.lower() in IMAGE_EXTENSIONS:
                entry = build_catalog_entry(
                    knowledge_key=knowledge_path.name,
                    image_path=file_path,
                    source_name=relative_path.name,
                    source_type="local_document_image",
                    title=relative_path.stem,
                    search_text=f"{relative_path.stem}\n{raw_text}\n{knowledge_text}",
                )
                if entry:
                    image_catalog_entries.append(entry)
            source_count += 1
        except Exception as exc:
            logger.warning("Skipping source document %s: %s", relative_path, exc)

    return {
        "documents_manifest": document_manifest,
        "source_documents_count": source_count,
        "image_catalog_entries": image_catalog_entries,
    }


def _create_selenium_driver():
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
    except ImportError as exc:
        raise RuntimeError("selenium is required for site parsing") from exc

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1600,2200")

    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(SITE_SCRAPER_PAGE_LOAD_TIMEOUT_SECONDS)
    return driver


def _crawl_source_pages(source_url: str) -> List[Dict]:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("beautifulsoup4 is required for site parsing") from exc

    driver = _create_selenium_driver()
    queue = deque([source_url])
    visited = set()
    pages: List[Dict] = []

    try:
        while queue and len(pages) < SITE_SCRAPER_MAX_PAGES:
            url = _normalize_url(queue.popleft())
            if url in visited or not _is_in_source_scope(url, source_url):
                continue

            visited.add(url)
            logger.info("Scraping site page %s", url)

            driver.get(url)
            time.sleep(SITE_SCRAPER_REQUEST_DELAY_SECONDS)

            soup = BeautifulSoup(driver.page_source, "html.parser")
            title = soup.title.get_text(strip=True) if soup.title else url
            text = "\n".join(soup.stripped_strings)

            links = []
            for anchor in soup.select("a[href]"):
                next_url = _normalize_url(urljoin(url, anchor.get("href")))
                if _is_in_source_scope(next_url, source_url) and next_url not in visited:
                    links.append(next_url)

            images = []
            for image in soup.select("img"):
                image_src = image.get("src") or image.get("data-src")
                if not image_src:
                    continue
                image_url = urljoin(url, image_src.split(" ")[0])
                if not _is_probable_photo(image, image_url):
                    continue
                images.append(
                    {
                        "url": image_url,
                        "alt": (image.get("alt") or "").strip(),
                        "width": image.get("width"),
                        "height": image.get("height"),
                    }
                )

            pages.append(
                {
                    "title": title,
                    "url": url,
                    "text": text,
                    "images": images,
                }
            )

            for next_url in links:
                if next_url not in visited:
                    queue.append(next_url)
    finally:
        driver.quit()

    return pages


async def _download_site_images(pages: Iterable[Dict]) -> None:
    RAG_SITE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    seen = set()
    download_jobs: List[tuple[str, Path, Dict]] = []

    for page in pages:
        for image in page["images"]:
            image_url = image["url"]
            if image_url in seen:
                continue
            seen.add(image_url)

            suffix = Path(urlparse(image_url).path).suffix or ".jpg"
            filename = hashlib.sha1(image_url.encode("utf-8")).hexdigest() + suffix[:5]
            target_path = RAG_SITE_IMAGES_DIR / filename
            image["local_path"] = str(target_path)
            download_jobs.append((image_url, target_path, image))

    if not download_jobs:
        return

    timeout = aiohttp.ClientTimeout(total=SITE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS)
    semaphore = asyncio.Semaphore(max(1, SITE_IMAGE_DOWNLOAD_CONCURRENCY))

    async def _download_one(session: aiohttp.ClientSession, image_url: str, target_path: Path) -> None:
        async with semaphore:
            try:
                async with session.get(image_url, timeout=timeout) as response:
                    if response.status != 200:
                        logger.warning("Failed to download image %s: status %s", image_url, response.status)
                        return
                    content_type = (response.headers.get("Content-Type") or "").lower()
                    if "svg" in content_type:
                        return

                    content_length = response.headers.get("Content-Length")
                    if content_length and int(content_length) < 30_000:
                        return

                    payload = await response.read()
                    if len(payload) < 30_000:
                        return

                    target_path.write_bytes(payload)
            except Exception as exc:
                logger.warning("Failed to download image %s: %s", image_url, exc)

    connector = aiohttp.TCPConnector(limit=max(1, SITE_IMAGE_DOWNLOAD_CONCURRENCY))
    async with aiohttp.ClientSession(connector=connector) as session:
        await asyncio.gather(
            *[_download_one(session, image_url, target_path) for image_url, target_path, _ in download_jobs]
        )


async def _process_site_pages() -> Dict:
    pages: List[Dict] = []
    image_catalog_entries: List[Dict] = []
    for source_url in _iter_configured_source_urls():
        pages.extend(await asyncio.to_thread(_crawl_source_pages, source_url))

    await _download_site_images(pages)

    for index, page in enumerate(pages, start=1):
        slug = _slugify(f"{index}-{page['title']}")

        raw_text = (
            f"Источник: {page['title']}\n"
            f"URL: {page['url']}\n\n"
            f"Текст страницы:\n{page['text']}\n\n"
            "Изображения:\n"
            + "\n".join(
                [
                    f"- {image['url']} alt={image.get('alt', '')} local={image.get('local_path', '')}"
                    for image in page["images"]
                ]
            )
        )
        (RAG_SOURCE_EXTRACTS_DIR / f"site__{slug}.txt").write_text(raw_text, encoding="utf-8")

        knowledge_text = await _normalize_site_page_for_knowledge(page)

        knowledge_path = RAG_KNOWLEDGE_DIR / f"site__{slug}.txt"
        knowledge_path.write_text(knowledge_text, encoding="utf-8")

        for image in page["images"]:
            local_path = image.get("local_path")
            if not local_path:
                continue

            entry = build_catalog_entry(
                knowledge_key=knowledge_path.name,
                image_path=local_path,
                source_name=page["title"],
                source_type="site_image",
                title=image.get("alt") or page["title"],
                page_url=page["url"],
                alt_text=image.get("alt"),
                search_text=(
                    f"{page['title']}\n"
                    f"{page['url']}\n"
                    f"{image.get('alt', '')}\n"
                    f"{page['text'][:2500]}\n"
                    f"{knowledge_text}"
                ),
            )
            if entry:
                image_catalog_entries.append(entry)

    return {
        "pages_scraped": len(pages),
        "site_last_run_at": _utcnow().isoformat(),
        "image_catalog_entries": image_catalog_entries,
    }


async def rebuild_knowledge_base(force_site_sync: bool = False) -> Dict:
    async with _knowledge_sync_lock:
        _remove_matching_files(RAG_SOURCE_EXTRACTS_DIR, "doc__")
        _remove_matching_files(RAG_KNOWLEDGE_DIR, "doc__")

        documents_result = await _process_local_documents()
        existing_state = _read_state()
        existing_catalog = load_image_catalog()
        site_result = {
            "pages_scraped": existing_state.get("pages_scraped", 0),
            "site_last_run_at": _discover_last_site_run_at(),
            "image_catalog_entries": [
                entry
                for entry in existing_catalog
                if entry.get("source_type") == "site_image"
            ],
        }

        if (
            force_site_sync
            or should_run_site_sync()
            or not site_result["site_last_run_at"]
            or not any(RAG_KNOWLEDGE_DIR.glob("site__*.txt"))
        ):
            _remove_matching_files(RAG_SOURCE_EXTRACTS_DIR, "site__")
            _remove_matching_files(RAG_KNOWLEDGE_DIR, "site__")
            _reset_directory(RAG_SITE_IMAGES_DIR)
            site_result = await _process_site_pages()

        image_catalog_entries = [
            *documents_result.get("image_catalog_entries", []),
            *site_result.get("image_catalog_entries", []),
        ]
        save_image_catalog(image_catalog_entries)

        indexed_chunks = await asyncio.to_thread(
            vector_index.index_documents_directory,
            RAG_KNOWLEDGE_DIR,
            True,
        )

        state = {
            "documents_manifest": documents_result["documents_manifest"],
            "documents_hash": _manifest_hash(documents_result["documents_manifest"]),
            "source_documents_count": documents_result["source_documents_count"],
            "knowledge_files_count": len(list(RAG_KNOWLEDGE_DIR.glob("*.txt"))),
            "knowledge_last_build_at": _utcnow().isoformat(),
            "pages_scraped": site_result["pages_scraped"],
            "site_last_run_at": site_result["site_last_run_at"],
            "indexed_chunks": indexed_chunks,
            "image_catalog_count": len(image_catalog_entries),
            "knowledge_sources": list(_iter_configured_source_urls()),
        }
        _write_state(state)

        return state


async def initialize_knowledge_base() -> Dict:
    has_knowledge_files = RAG_KNOWLEDGE_DIR.exists() and any(RAG_KNOWLEDGE_DIR.glob("*.txt"))
    has_image_catalog = RAG_IMAGE_CATALOG_FILE.exists()
    state = _read_state()
    manifest = _source_files_manifest()

    if not has_knowledge_files or not has_image_catalog:
        state.update(
            {
                "documents_manifest": manifest,
                "documents_hash": _manifest_hash(manifest),
                "source_documents_count": len(manifest),
                "knowledge_files_count": len(list(RAG_KNOWLEDGE_DIR.glob("*.txt"))),
                "pages_scraped": len(list(RAG_KNOWLEDGE_DIR.glob("site__*.txt"))),
                "site_last_run_at": _discover_last_site_run_at(),
                "image_catalog_count": len(load_image_catalog()) if has_image_catalog else 0,
                "knowledge_sources": list(_iter_configured_source_urls()),
            }
        )
        state["indexed_chunks"] = 0
        _write_state(state)
        return state

    indexed_chunks = await asyncio.to_thread(
        vector_index.index_documents_directory,
        RAG_KNOWLEDGE_DIR,
        True,
    )
    state.update(
        {
            "documents_manifest": manifest,
            "documents_hash": _manifest_hash(manifest),
            "source_documents_count": len(manifest),
            "knowledge_files_count": len(list(RAG_KNOWLEDGE_DIR.glob("*.txt"))),
            "pages_scraped": len(list(RAG_KNOWLEDGE_DIR.glob("site__*.txt"))),
            "site_last_run_at": _discover_last_site_run_at(),
            "image_catalog_count": len(load_image_catalog()),
            "knowledge_sources": list(_iter_configured_source_urls()),
        }
    )
    state["indexed_chunks"] = indexed_chunks
    _write_state(state)
    return state


async def run_knowledge_sync_loop() -> None:
    while True:
        try:
            if should_run_weekly_knowledge_refresh():
                logger.info("Weekly knowledge base refresh started")
                await rebuild_knowledge_base(force_site_sync=True)
                logger.info("Knowledge base refresh completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Background knowledge sync failed: %s", exc, exc_info=True)

        await asyncio.sleep(KNOWLEDGE_SYNC_LOOP_INTERVAL_SECONDS)
