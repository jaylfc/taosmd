"""A session summary gets a real duration, or none at all."""

from __future__ import annotations

import asyncio

import pytest

from taosmd.crystallize import CrystalStore


def _run(coro):
    return asyncio.run(coro)


async def _fake_llm(
    self, conversation, llm_url, model, llm_backend="ollama", data_dir=None
):
    return "summary", [], [], []


async def _fresh_store(tmp_path):
    store = CrystalStore(tmp_path / "crystals.db")
    await store.init()
    return store


def _enable_crystallise(monkeypatch):
    monkeypatch.setattr(
        "taosmd.agents.is_task_enabled",
        lambda name, task, data_dir=None: True,
    )


@pytest.mark.asyncio
async def test_missing_last_timestamp_gives_zero_duration(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        result = await store.crystallize(
            "s1",
            [
                {"role": "user", "content": "a", "timestamp": 1700000000.0},
                {"role": "assistant", "content": "b"},
            ],
            agent_name="a",
        )
        row = store._conn.execute(
            "SELECT duration_seconds FROM crystals WHERE session_id = 's1'"
        ).fetchone()
    finally:
        await store.close()

    assert result["duration_seconds"] == 0.0
    assert row["duration_seconds"] == 0.0


@pytest.mark.asyncio
async def test_duration_uses_two_real_timestamps(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        result = await store.crystallize(
            "s1",
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b", "timestamp": 100.0},
                {"role": "user", "content": "c", "timestamp": 160.0},
            ],
            agent_name="a",
        )
        row = store._conn.execute(
            "SELECT duration_seconds FROM crystals WHERE session_id = 's1'"
        ).fetchone()
    finally:
        await store.close()

    assert result["duration_seconds"] == 60.0
    assert row["duration_seconds"] == 60.0


@pytest.mark.asyncio
async def test_duration_uses_min_and_max_when_out_of_order(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        result = await store.crystallize(
            "s1",
            [
                {"role": "user", "content": "a", "timestamp": 100.0},
                {"role": "assistant", "content": "b", "timestamp": 50.0},
                {"role": "user", "content": "c", "timestamp": 75.0},
            ],
            agent_name="a",
        )
        row = store._conn.execute(
            "SELECT duration_seconds FROM crystals WHERE session_id = 's1'"
        ).fetchone()
    finally:
        await store.close()

    assert result["duration_seconds"] == 50.0
    assert row["duration_seconds"] == 50.0


@pytest.mark.asyncio
async def test_no_real_timestamps_and_bool_give_zero(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        result = await store.crystallize(
            "s1",
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b", "timestamp": True},
            ],
            agent_name="a",
        )
        row = store._conn.execute(
            "SELECT duration_seconds FROM crystals WHERE session_id = 's1'"
        ).fetchone()
    finally:
        await store.close()

    assert result["duration_seconds"] == 0.0
    assert row["duration_seconds"] == 0.0
