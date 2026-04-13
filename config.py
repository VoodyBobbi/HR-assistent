"""Project configuration for the HR Telegram assistant."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is not set in .env file")
    return value


def _parse_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_env(name: str, default: str) -> tuple[str, ...]:
    raw_value = os.getenv(name, default)
    return tuple(item.strip() for item in raw_value.split(",") if item.strip())


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
RAG_ROOT_DIR = DATA_DIR / "rag"
RAG_SOURCE_EXTRACTS_DIR = RAG_ROOT_DIR / "source_extracts"
RAG_KNOWLEDGE_DIR = RAG_ROOT_DIR / "knowledge_docs"
RAG_DB_DIR = RAG_ROOT_DIR / "chroma_db"
RAG_IMAGE_CATALOG_FILE = RAG_ROOT_DIR / "image_catalog.json"
RAG_STATE_FILE = RAG_ROOT_DIR / "state.json"
RAG_SITE_IMAGES_DIR = RAG_ROOT_DIR / "site_images"
GENERATED_IMAGES_DIR = DATA_DIR / "generated_images"
TEMP_FILES_DIR = DATA_DIR / "tmp"

for directory in (
    DATA_DIR,
    DOCUMENTS_DIR,
    RAG_ROOT_DIR,
    RAG_SOURCE_EXTRACTS_DIR,
    RAG_KNOWLEDGE_DIR,
    RAG_DB_DIR,
    RAG_SITE_IMAGES_DIR,
    GENERATED_IMAGES_DIR,
    TEMP_FILES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


TELEGRAM_BOT_TOKEN = _require_env("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = _require_env("OPENAI_API_KEY")
TELEGRAM_API_URL = os.getenv("TELEGRAM_API_URL") or None
TELEGRAM_FILE_URL = os.getenv("TELEGRAM_FILE_URL") or None
TELEGRAM_PROXY = os.getenv("TELEGRAM_PROXY") or None
TELEGRAM_REQUEST_TIMEOUT = int(os.getenv("TELEGRAM_REQUEST_TIMEOUT", "60"))
TELEGRAM_CONNECTIVITY_TIMEOUT = int(
    os.getenv("TELEGRAM_CONNECTIVITY_TIMEOUT", "15")
)
TELEGRAM_POLLING_TIMEOUT = int(os.getenv("TELEGRAM_POLLING_TIMEOUT", "10"))
TELEGRAM_RETRY_DELAY_SECONDS = float(
    os.getenv("TELEGRAM_RETRY_DELAY_SECONDS", "5")
)

USE_PROXYAPI = _parse_bool_env("USE_PROXYAPI", True)
PROXYAPI_BASE_URL = "https://api.proxyapi.ru/openai/v1"
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or (
    PROXYAPI_BASE_URL if USE_PROXYAPI else "https://api.openai.com/v1"
)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = Path(os.getenv("LOG_FILE", str(BASE_DIR / "bot.log")))
TELEGRAM_LOG_LEVEL = os.getenv("TELEGRAM_LOG_LEVEL", "ERROR").upper()


class BotMode:
    RAG = "rag"
    VOICE = "voice"


class VoiceType:
    ALLOY = "alloy"
    ECHO = "echo"
    NOVA = "nova"
    FABLE = "fable"
    ONYX = "onyx"
    SHIMMER = "shimmer"


DEFAULT_MODE = os.getenv("BOT_MODE", BotMode.RAG)
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", VoiceType.ALLOY)

GPT_MODEL = os.getenv("GPT_MODEL", "gpt-4o")
KNOWLEDGE_REVIEW_MODEL = os.getenv("KNOWLEDGE_REVIEW_MODEL", "gpt-4o-mini")
KNOWLEDGE_REVIEW_MAX_TOKENS = int(
    os.getenv("KNOWLEDGE_REVIEW_MAX_TOKENS", "900")
)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-1")
TTS_MODEL = os.getenv("TTS_MODEL", "tts-1")
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "dall-e-3")
IMAGE_INTENT_MODEL = os.getenv("IMAGE_INTENT_MODEL", "gpt-5.4-nano")
IMAGE_INTENT_MAX_TOKENS = int(os.getenv("IMAGE_INTENT_MAX_TOKENS", "120"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1500"))
MAX_HISTORY_LENGTH = int(os.getenv("MAX_HISTORY_LENGTH", "10"))
MANAGER_PHONE = os.getenv("MANAGER_PHONE", "4-23-98")

RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
IMAGE_MIME_TYPES = ("image/jpeg", "image/png", "image/webp")
KNOWLEDGE_SOURCE_EXTENSIONS = (
    ".pdf",
    ".txt",
    ".md",
    ".xlsx",
    ".xls",
    ".docx",
    *IMAGE_EXTENSIONS,
)
KNOWLEDGE_UPLOAD_EXTENSIONS = (".pdf", ".txt", ".md", ".xlsx", ".xls", ".docx")
KNOWLEDGE_UPLOAD_MIME_TYPES = (
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
)
INDEXABLE_DOCUMENT_EXTENSIONS = (".pdf", ".txt", ".md", ".xlsx", ".xls")

KNOWLEDGE_SOURCE_URLS = _parse_csv_env(
    "KNOWLEDGE_SOURCE_URLS",
    "https://polati.ru/ru/",
)
SITE_SYNC_INTERVAL_DAYS = int(os.getenv("SITE_SYNC_INTERVAL_DAYS", "7"))
KNOWLEDGE_SYNC_LOOP_INTERVAL_SECONDS = int(
    os.getenv("KNOWLEDGE_SYNC_LOOP_INTERVAL_SECONDS", "3600")
)
SITE_SCRAPER_MAX_PAGES = int(os.getenv("SITE_SCRAPER_MAX_PAGES", "20"))
SITE_SCRAPER_REQUEST_DELAY_SECONDS = float(
    os.getenv("SITE_SCRAPER_REQUEST_DELAY_SECONDS", "1.0")
)
SITE_SCRAPER_PAGE_LOAD_TIMEOUT_SECONDS = int(
    os.getenv("SITE_SCRAPER_PAGE_LOAD_TIMEOUT_SECONDS", "45")
)
SITE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS = int(
    os.getenv("SITE_IMAGE_DOWNLOAD_TIMEOUT_SECONDS", "8")
)
SITE_IMAGE_DOWNLOAD_CONCURRENCY = int(
    os.getenv("SITE_IMAGE_DOWNLOAD_CONCURRENCY", "8")
)
