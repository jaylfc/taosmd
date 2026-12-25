"""get_session returns the newest summary; bad timestamps are ignored."""

from __future__ import annotations

import pytest

from taosmd.crystallize import CrystalStore


def _enable_crystallise(monkeypatch):
    monkeypatch.setattr(
        "taosmd.agents.is_task_enabled",
        lambda name, task, data_dir=None: True,
    )


async def _fresh_store(tmp_path):
    store = CrystalStore(tmp_path / "crystals.db")
    await store.init()
    return store


def _fake_llm_factory(narratives):
    it = iter(narratives)

    async def _fake_llm(
        self, conversation, llm_url, model, llm_backend="ollama", data_dir=None
    ):
        return next(it), [], [], []

    return _fake_llm


@pytest.mark.asyncio
async def test_get_session_returns_newest_summary_and_keeps_both_rows(
    tmp_path, monkeypatch
):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(
        CrystalStore,
        "_llm_crystallize",
        _fake_llm_factory(["first summary", "second summary"]),
    )

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello again"}], agent_name="a"
        )
        got = await store.get_session("s1")
        count = store._conn.execute(
            "SELECT COUNT(*) FROM crystals WHERE session_id = 's1'"
        ).fetchone()[0]
    finally:
        await store.close()

    assert got["narrative"] == "second summary"
    assert count == 2


@pytest.mark.asyncio
async def test_get_session_same_created_at_returns_last_added_row(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(
        CrystalStore,
        "_llm_crystallize",
        _fake_llm_factory(["first summary", "second summary"]),
    )

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello again"}], agent_name="a"
        )
        store._conn.execute(
            "UPDATE crystals SET created_at = 1000.0 WHERE session_id = 's1'"
        )
        store._conn.commit()
        got = await store.get_session("s1")
        count = store._conn.execute(
            "SELECT COUNT(*) FROM crystals WHERE session_id = 's1'"
        ).fetchone()[0]
    finally:
        await store.close()

    assert got["narrative"] == "second summary"
    assert count == 2


@pytest.mark.asyncio
async def test_get_session_higher_created_at_added_first_wins(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(
        CrystalStore,
        "_llm_crystallize",
        _fake_llm_factory(["first summary", "second summary"]),
    )

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello again"}], agent_name="a"
        )
        rows = store._conn.execute(
            "SELECT rowid, narrative FROM crystals WHERE session_id = 's1' ORDER BY rowid"
        ).fetchall()
        # Make the row added first (lower rowid) have the higher created_at.
        store._conn.execute(
            "UPDATE crystals SET created_at = 2000.0 WHERE rowid = ?",
            (rows[0]["rowid"],),
        )
        store._conn.execute(
            "UPDATE crystals SET created_at = 1000.0 WHERE rowid = ?",
            (rows[1]["rowid"],),
        )
        store._conn.commit()
        got = await store.get_session("s1")
    finally:
        await store.close()

    assert got["narrative"] == "first summary"


@pytest.mark.asyncio
async def test_get_session_unknown_returns_none(tmp_path):
    store = await _fresh_store(tmp_path)
    try:
        assert await store.get_session("missing") is None
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_non_finite_timestamps_ignored_for_duration_and_start(
    tmp_path, monkeypatch
):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(
        CrystalStore,
        "_llm_crystallize",
        _fake_llm_factory(["summary", "summary", "summary"]),
    )

    store = await _fresh_store(tmp_path)
    try:
        cases = [
            [
                {"role": "user", "content": "a", "timestamp": 100.0},
                {"role": "assistant", "content": "b", "timestamp": float("inf")},
                {"role": "user", "content": "c", "timestamp": 160.0},
            ],
            [
                {"role": "user", "content": "a", "timestamp": 100.0},
                {"role": "assistant", "content": "b", "timestamp": float("nan")},
                {"role": "user", "content": "c", "timestamp": 160.0},
            ],
            [
                {"role": "user", "content": "a", "timestamp": 100.0},
                {"role": "assistant", "content": "b", "timestamp": float("-inf")},
                {"role": "user", "content": "c", "timestamp": 160.0},
            ],
        ]
        results = []
        for i, turns in enumerate(cases):
            results.append(
                await store.crystallize(f"s{i}", turns, agent_name="a")
            )
        rows = store._conn.execute(
            "SELECT session_id, duration_seconds, session_start FROM crystals ORDER BY session_id"
        ).fetchall()
    finally:
        await store.close()

    for result in results:
        assert result["duration_seconds"] == 60.0
        assert result["session_start"] == 100.0
    for row in rows:
        assert row["duration_seconds"] == 60.0
        assert row["session_start"] == 100.0
