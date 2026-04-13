"""Tests for knowledge sync scheduling policy."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from services import knowledge_sync


def test_should_run_weekly_knowledge_refresh_requires_previous_successful_build(monkeypatch):
    monkeypatch.setattr(knowledge_sync, "_discover_last_knowledge_build_at", Mock(return_value=None))

    assert knowledge_sync.should_run_weekly_knowledge_refresh() is False


def test_should_run_weekly_knowledge_refresh_after_seven_days(monkeypatch):
    now = datetime(2026, 4, 13, tzinfo=timezone.utc)
    last_build = (now - timedelta(days=7, minutes=1)).isoformat()

    monkeypatch.setattr(knowledge_sync, "_discover_last_knowledge_build_at", Mock(return_value=last_build))

    assert knowledge_sync.should_run_weekly_knowledge_refresh(now=now) is True


@pytest.mark.asyncio
async def test_initialize_knowledge_base_does_not_rebuild_when_base_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(knowledge_sync, "RAG_KNOWLEDGE_DIR", tmp_path / "knowledge")
    monkeypatch.setattr(knowledge_sync, "RAG_IMAGE_CATALOG_FILE", tmp_path / "image_catalog.json")
    monkeypatch.setattr(knowledge_sync, "_read_state", Mock(return_value={}))
    monkeypatch.setattr(knowledge_sync, "_write_state", Mock())
    monkeypatch.setattr(knowledge_sync, "_source_files_manifest", Mock(return_value=[]))
    monkeypatch.setattr(knowledge_sync, "_manifest_hash", Mock(return_value="abc123"))
    monkeypatch.setattr(knowledge_sync, "_discover_last_site_run_at", Mock(return_value=None))
    monkeypatch.setattr(knowledge_sync, "_iter_configured_source_urls", Mock(return_value=()))
    monkeypatch.setattr(knowledge_sync, "load_image_catalog", Mock(return_value=[]))
    monkeypatch.setattr(knowledge_sync, "rebuild_knowledge_base", AsyncMock())

    state = await knowledge_sync.initialize_knowledge_base()

    assert state["indexed_chunks"] == 0
    knowledge_sync.rebuild_knowledge_base.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_knowledge_sync_loop_rebuilds_only_on_weekly_schedule(monkeypatch):
    monkeypatch.setattr(knowledge_sync, "should_run_weekly_knowledge_refresh", Mock(return_value=True))
    monkeypatch.setattr(knowledge_sync, "rebuild_knowledge_base", AsyncMock())
    monkeypatch.setattr(knowledge_sync.asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))

    with pytest.raises(asyncio.CancelledError):
        await knowledge_sync.run_knowledge_sync_loop()

    knowledge_sync.rebuild_knowledge_base.assert_awaited_once_with(force_site_sync=True)
