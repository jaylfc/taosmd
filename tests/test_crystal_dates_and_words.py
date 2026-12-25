"""Session crystals keep their real session date and can be found with a question."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from taosmd.crystallize import CrystalStore


def _run(coro):
    return asyncio.run(coro)


OLD_CRYSTALS_SCHEMA = """
CREATE TABLE crystals (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    agent_name TEXT,
    narrative TEXT NOT NULL,
    outcomes TEXT NOT NULL DEFAULT '[]',
    lessons TEXT NOT NULL DEFAULT '[]',
    files_affected TEXT NOT NULL DEFAULT '[]',
    turn_count INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    catalog_session_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_crystals_session ON crystals(session_id);
CREATE INDEX IF NOT EXISTS idx_crystals_agent ON crystals(agent_name);
CREATE INDEX IF NOT EXISTS idx_crystals_created ON crystals(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_crystals_catalog ON crystals(catalog_session_id);
CREATE VIRTUAL TABLE IF NOT EXISTS crystals_fts USING fts5(
    narrative,
    outcomes,
    lessons,
    content='crystals',
    content_rowid='rowid',
    tokenize='porter unicode61'
);
"""


async def _fake_llm(
    self, conversation, llm_url, model, llm_backend="ollama", data_dir=None
):
    return "The release was moved to Friday", [], [], []


async def _fresh_store(tmp_path):
    store = CrystalStore(tmp_path / "crystals.db")
    await store.init()
    return store


async def _fake_llm_ranked(
    self, conversation, llm_url, model, llm_backend="ollama", data_dir=None
):
    # Only agent a's session says "alpha"; every other summary repeats the word
    # and so ranks above a's.
    if "alpha" in conversation:
        return "The release was moved to Friday", [], [], []
    return "release release release", [], [], []


def _enable_crystallise(monkeypatch):
    monkeypatch.setattr(
        "taosmd.agents.is_task_enabled",
        lambda name, task, data_dir=None: True,
    )


@pytest.mark.asyncio
async def test_search_words_finds_summary_that_search_misses(tmp_path, monkeypatch):
    # RED-FIRST: search_words finds the summary with an ordinary question while
    # search() (whole question as one FTS5 query) returns nothing.
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        words = await store.search_words("When was the release moved?")
        plain = await store.search("When was the release moved?")
    finally:
        await store.close()

    assert plain == []
    assert len(words) == 1
    assert words[0]["narrative"] == "The release was moved to Friday"


@pytest.mark.asyncio
async def test_old_store_keeps_rows_null_session_start(tmp_path, monkeypatch):
    # An old store built with the schema from before this card opens, keeps its
    # rows, has session_start NULL, and opens a second time without a change.
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    db_path = tmp_path / "crystals.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(OLD_CRYSTALS_SCHEMA)
    conn.execute(
        "INSERT INTO crystals "
        "(id, session_id, agent_name, narrative, created_at) "
        "VALUES ('c1', 's1', 'a', 'The release was moved to Friday', 1.0)"
    )
    conn.commit()
    before = conn.execute("SELECT narrative FROM crystals").fetchall()
    version_before = conn.execute("PRAGMA user_version").fetchone()[0]
    conn.close()

    store = CrystalStore(db_path)
    await store.init()
    try:
        cols = {row[1] for row in store._conn.execute("PRAGMA table_info(crystals)")}
        assert "session_start" in cols
        assert (
            store._conn.execute("SELECT session_start FROM crystals").fetchone()[0]
            is None
        )
        rows = store._conn.execute("SELECT narrative FROM crystals").fetchall()
        assert [tuple(r) for r in rows] == before
        version_after = store._conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        await store.close()

    assert version_after == version_before + 2, (
        f"expected two new migration steps, user_version {version_before} -> {version_after}"
    )

    store = CrystalStore(db_path)
    await store.init()
    try:
        assert (
            store._conn.execute("PRAGMA user_version").fetchone()[0]
            == version_after
        )
        rows = store._conn.execute("SELECT narrative FROM crystals").fetchall()
        assert [tuple(r) for r in rows] == before
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_session_start_is_smallest_numeric_timestamp(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1",
            [
                {"role": "user", "content": "a", "timestamp": 100.0},
                {"role": "assistant", "content": "b", "timestamp": 50.0},
                {"role": "user", "content": "c", "timestamp": 75.0},
            ],
            agent_name="a",
        )
        with_ts = store._conn.execute(
            "SELECT session_start FROM crystals WHERE session_id = 's1'"
        ).fetchone()[0]

        await store.crystallize(
            "s2",
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
            agent_name="a",
        )
        without_ts = store._conn.execute(
            "SELECT session_start FROM crystals WHERE session_id = 's2'"
        ).fetchone()[0]

        # A bool is not a number.
        await store.crystallize(
            "s3",
            [
                {"role": "user", "content": "a", "timestamp": True},
                {"role": "assistant", "content": "b", "timestamp": 3.0},
            ],
            agent_name="a",
        )
        bool_ts = store._conn.execute(
            "SELECT session_start FROM crystals WHERE session_id = 's3'"
        ).fetchone()[0]
    finally:
        await store.close()

    assert with_ts == 50.0
    assert without_ts is None
    assert bool_ts == 3.0


@pytest.mark.asyncio
async def test_agents_filter_excludes_other_agents_and_agentless_rows(
    tmp_path, monkeypatch,
):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm_ranked)

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s-a", [{"role": "user", "content": "alpha release"}], agent_name="a"
        )
        await store.crystallize(
            "s-b", [{"role": "user", "content": "beta release"}], agent_name="b"
        )
        await store.crystallize(
            "s-none", [{"role": "user", "content": "gamma release"}], agent_name=None
        )
        for i in range(20):
            await store.crystallize(
                f"s-b-{i}",
                [{"role": "user", "content": f"beta release {i}"}],
                agent_name="b",
            )

        hits = await store.search_words("release", agents=["a"], limit=5)
        empty = await store.search_words("release", agents=[], limit=5)
        all_hits = await store.search_words("release", limit=5)
        no_filter = await store.search_words("release", agents=None, limit=100)
    finally:
        await store.close()

    assert [hit["agent_name"] for hit in hits] == ["a"]
    assert empty == []
    # 21 better-matching rows belong to b or to no agent; the filter is applied
    # in SQL before LIMIT, so only agent a's row survives.
    assert len(hits) == 1
    assert all(hit["agent_name"] == "a" for hit in hits)
    # Without the filter the five best rows are all someone else's: a filter
    # applied after LIMIT would lose agent a's row.
    assert len(all_hits) == 5
    assert "a" not in [hit["agent_name"] for hit in all_hits]
    # 1 (a) + 21 (b) + 1 (no agent) all contain "release".
    assert len(no_filter) == 23


@pytest.mark.asyncio
async def test_search_words_handles_punctuation_and_operators(tmp_path, monkeypatch):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        for query in [
            "When was the release moved?",
            '"the" AND NEAR( *',
            "release*",
            "it is",
        ]:
            hits = await store.search_words(query, agents=["a"])
            assert isinstance(hits, list)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_search_words_with_no_words_returns_empty_without_query(
    tmp_path, monkeypatch,
):
    _enable_crystallise(monkeypatch)
    monkeypatch.setattr(CrystalStore, "_llm_crystallize", _fake_llm)

    store = await _fresh_store(tmp_path)
    try:
        await store.crystallize(
            "s1", [{"role": "user", "content": "hello"}], agent_name="a"
        )
        assert await store.search_words("a b") == []
        assert await store.search_words("") == []
        assert await store.search_words("?! . ,") == []
    finally:
        await store.close()
