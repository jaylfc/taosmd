"""A blanked secret is gone for good, so its count outlives the process."""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from taosmd import api, keywrap
from taosmd.archive import ArchiveStore
from taosmd.legacy_import import legacy_import
from tests._seal_support import TOKEN


@pytest.fixture(autouse=True)
def _clean_state():
    keywrap._reset_process_state()
    yield
    keywrap._reset_process_state()


async def _open(tmp_path):
    store = ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "archive-index.db")
    await store.init()
    return store


def _cannot_seal(monkeypatch, store):
    monkeypatch.setattr(store, "_seal_prepare", lambda hits: None)


@pytest.mark.asyncio
async def test_the_total_survives_a_reopen(tmp_path, monkeypatch):
    store = await _open(tmp_path)
    assert store.sealing_summary() == {
        "state": "ready", "redacted_total": 0, "last_redacted_at": None, "waiting_for_rewrap": 0,
        "unsynced_key_dirs": 0}
    await store.record("conversation", {"content": "sealed " + TOKEN})
    assert store.sealing_summary()["redacted_total"] == 0, "a sealed secret is not a lost one"
    _cannot_seal(monkeypatch, store)
    before = time.time()
    await store.record("conversation", {"content": "key " + TOKEN})
    await store.record("conversation", {"content": "key " + TOKEN})
    await store.record("conversation", {"content": "nothing to hide"})
    first = store.sealing_summary()
    assert first["redacted_total"] == 2 and before <= first["last_redacted_at"] <= time.time()
    await store.close()

    store = await _open(tmp_path)
    try:
        assert store.sealing_summary()["redacted_total"] == 2
        assert store.sealing_summary()["last_redacted_at"] == first["last_redacted_at"]
        _cannot_seal(monkeypatch, store)
        await store.record("conversation", {"content": "key " + TOKEN})
        assert store.sealing_summary()["redacted_total"] == 3
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_a_span_that_cannot_be_sealed_counts_too(tmp_path, monkeypatch):
    store = await _open(tmp_path)
    try:
        monkeypatch.setattr(store, "_seal_finish", lambda *a, **k: {"seal": {"n": 1, "lost": 1}})
        await store.record("conversation", {"content": "key " + TOKEN})
        assert store.sealing_summary()["redacted_total"] == 1
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_the_turn_is_saved_when_the_counter_cannot_be_written(tmp_path, monkeypatch):
    store = await _open(tmp_path)
    try:
        store._conn.execute(
            "CREATE TRIGGER no_count BEFORE INSERT ON archive_settings "
            "WHEN NEW.key LIKE 'sealing_redacted%' BEGIN SELECT RAISE(ABORT, 'no'); END")
        store._conn.commit()
        _cannot_seal(monkeypatch, store)
        row_id = await store.record("conversation", {"content": "kept " + TOKEN})
        assert (await store.get_event(row_id))["data"]["content"].startswith("kept ")
        assert not store._conn.in_transaction
        assert await store.record("conversation", {"content": "next"}) == row_id + 1
        assert keywrap.process_redacted() is True, "health still tells, even without the counter"
    finally:
        await store.close()
    with sqlite3.connect(tmp_path / "archive-index.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM archive_index").fetchone()[0] == 2


@pytest.mark.asyncio
async def test_health_flag_is_set_by_a_redaction_and_only_for_this_process(tmp_path, monkeypatch):
    store = await _open(tmp_path)
    try:
        await store.record("conversation", {"content": "sealed " + TOKEN})
        assert keywrap.process_redacted() is False
        _cannot_seal(monkeypatch, store)
        await store.record("conversation", {"content": "key " + TOKEN})
        assert keywrap.process_redacted() is True
    finally:
        await store.close()
    assert keywrap.process_redacted() is True, "closing a store does not hide it"
    keywrap._reset_process_state()  # what a fresh process starts with
    assert keywrap.process_redacted() is False


@pytest.mark.asyncio
async def test_stats_show_counts_and_times_only(tmp_path, monkeypatch):
    stores = await api._ensure_stores(str(tmp_path))
    _cannot_seal(monkeypatch, stores["archive"])
    await stores["archive"].record("conversation", {"content": "key " + TOKEN}, agent_name="agent-x")
    out = (await api.dashboard_stats(data_dir=str(tmp_path)))["sealing"]
    assert set(out) == {"state", "redacted_total", "last_redacted_at", "waiting_for_rewrap", "unsynced_key_dirs"}
    assert out["redacted_total"] == 1 and out["waiting_for_rewrap"] == 0
    assert "agent-x" not in json.dumps(out)


def test_import_says_that_keys_are_not_copied(tmp_path, capsys):
    src, dest = tmp_path / "old", tmp_path / "new"
    (src / "archive").mkdir(parents=True)
    (src / "archive" / "a.jsonl").write_text("{}\n")
    (src / "keys" / "wraps").mkdir(parents=True)
    for apply in (False, True):
        assert legacy_import(src, dest, apply=apply) == 0
        out = capsys.readouterr().out
        assert str(src / "keys") in out and "cannot be opened" in out
    assert not (dest / "keys").exists()


def test_import_says_nothing_about_keys_when_there_are_none(tmp_path, capsys):
    src = tmp_path / "old"
    (src / "archive").mkdir(parents=True)
    (src / "archive" / "a.jsonl").write_text("{}\n")
    assert legacy_import(src, tmp_path / "new", apply=True) == 0
    assert "keys" not in capsys.readouterr().out
