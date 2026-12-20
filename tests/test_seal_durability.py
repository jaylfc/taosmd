"""Directory syncs, a stalled re-wrap, the drain after recovery, and summary offsets."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import threading
import time

import pytest

from tests._seal_support import TOKEN, jsonl_lines, keywrap_module, last_record
from taosmd.archive import ArchiveStore


@pytest.fixture
def kw():
    mod = keywrap_module()
    if not mod._mlkem_supported():
        pytest.skip("this cryptography build has no ML-KEM")
    mod._DIRS_UNSYNCED.clear()
    mod._DIRS_WARNED.clear()
    yield mod
    mod._DIRS_UNSYNCED.clear()
    mod._DIRS_WARNED.clear()


def _store(tmp_path):
    return ArchiveStore(archive_dir=tmp_path / "archive", index_path=tmp_path / "archive-index.db")


def _spooled(kw, monkeypatch, keys, n=3):
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s = kw.Sealer(keys)
        s.open()
        for i in range(n):
            assert s.wrap(bytes([i]) * 32, f"d{i}") == "spool"
    h = kw.Sealer(keys)
    h.open()
    return h


def _spool_logs(keys):
    return sorted((keys / "wraps").glob("spool-*.jsonl"))


def _fail_dir_sync(monkeypatch, kw, bad, code=errno.EIO):
    """fsync of the directories in ``bad`` fails with ``code``; every other fsync is real."""
    real = os.fsync
    state = {"on": True, "failed": 0}
    ids = lambda: {(os.stat(p).st_dev, os.stat(p).st_ino) for p in bad if os.path.isdir(p)}

    def fsync(fd):
        st = os.fstat(fd)
        if state["on"] and (st.st_dev, st.st_ino) in ids():
            state["failed"] += 1
            raise OSError(code, "injected")
        return real(fd)

    monkeypatch.setattr(kw.os, "fsync", fsync)
    return state


@pytest.mark.skipif(os.name != "posix", reason="directory sync is POSIX only")
def test_every_new_key_directory_is_synced_into_its_parent(kw, monkeypatch, tmp_path):
    keys = tmp_path / "a" / "b" / "keys"
    synced = []
    real = kw._sync_dir_once
    monkeypatch.setattr(kw, "_sync_dir_once", lambda p: (synced.append(p), real(p))[1])
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(b"k" * 32, "d") == "hybrid"
    for created in (tmp_path / "a", tmp_path / "a" / "b", keys, keys / "wraps"):
        assert created.parent in synced, created
    synced.clear()
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        s2 = kw.Sealer(keys)
        s2.open()
        assert s2.wrap(b"k" * 32, "e") == "spool"
    assert keys in synced  # for the new spool/


@pytest.mark.skipif(os.name != "posix", reason="directory sync is POSIX only")
def test_a_failed_directory_sync_keeps_the_secret_and_is_tried_again(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    (keys / "wraps").mkdir(parents=True)
    state = _fail_dir_sync(monkeypatch, kw, [keys / "wraps"])
    s = kw.Sealer(keys)
    s.open()
    assert s.wrap(b"k" * 32, "d") == "hybrid"
    assert state["failed"] and keys / "wraps" in kw._DIRS_UNSYNCED
    state["on"] = False
    kw._fsync_dir(keys)  # any later directory sync also tries the ones that failed
    assert not kw._DIRS_UNSYNCED
    assert s.get_dek("d") == b"k" * 32


@pytest.mark.skipif(os.name != "posix", reason="directory sync is POSIX only")
@pytest.mark.parametrize("where", ["wraps", ".", ".."])
def test_the_spool_is_not_deleted_until_the_hybrid_log_is_durable(kw, monkeypatch, tmp_path, where):
    keys = tmp_path / "keys"
    h = _spooled(kw, monkeypatch, keys)
    state = _fail_dir_sync(monkeypatch, kw, [keys / where])
    h.rewrap_spool()
    assert _spool_logs(keys) and list((keys / "spool").glob("*.key"))
    assert all(h.get_dek(f"d{i}") == bytes([i]) * 32 for i in range(3))
    state["on"] = False
    h.rewrap_spool()
    assert not _spool_logs(keys) and not list((keys / "spool").glob("*.key"))
    assert all(h.get_dek(f"d{i}") == bytes([i]) * 32 for i in range(3))


@pytest.mark.skipif(os.name != "posix", reason="directory sync is POSIX only")
def test_a_file_system_without_directory_sync_still_drains(kw, monkeypatch, tmp_path):
    keys = tmp_path / "keys"
    h = _spooled(kw, monkeypatch, keys)
    _fail_dir_sync(monkeypatch, kw, [keys / "wraps", keys, tmp_path], errno.EINVAL)
    h.rewrap_spool()
    assert not _spool_logs(keys) and not kw._DIRS_UNSYNCED


@pytest.mark.asyncio
async def test_close_returns_when_a_rewrap_step_is_stuck(kw, monkeypatch, tmp_path):
    _spooled(kw, monkeypatch, tmp_path / "keys")
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 0.0)
    monkeypatch.setattr(ArchiveStore, "CLOSE_DRAIN_SECONDS", 0.2)
    monkeypatch.setattr(ArchiveStore, "STEP_GRACE_SECONDS", 0.2, raising=False)
    gate, entered = threading.Event(), threading.Event()
    real = kw.Sealer._rewrap_file

    def stuck(self, *a, **k):
        entered.set()
        gate.wait(20)  # a disk that does not answer, while the step holds the Sealer's lock
        yield from real(self, *a, **k)

    monkeypatch.setattr(kw.Sealer, "_rewrap_file", stuck)
    store = _store(tmp_path)
    await store.init()
    try:
        await asyncio.to_thread(entered.wait, 10)
        t0 = time.monotonic()
        await asyncio.wait_for(store.close(), 10)
        assert time.monotonic() - t0 < 5
        assert _spool_logs(tmp_path / "keys")  # kept for the next open
    finally:
        gate.set()
    monkeypatch.setattr(kw.Sealer, "_rewrap_file", real)
    monkeypatch.setattr(ArchiveStore, "INIT_DRAIN_SECONDS", 10.0)
    again = _store(tmp_path)
    await again.init()
    assert not _spool_logs(tmp_path / "keys")
    assert again._sealer.get_dek("d0") == bytes([0]) * 32
    await again.close()


@pytest.mark.asyncio
async def test_a_running_store_drains_its_spool_once_hybrid_works_again(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = kw.Sealer._hybrid_wrap

    def broken(self, *a, **k):
        raise OSError("for a while")

    monkeypatch.setattr(kw.Sealer, "_hybrid_wrap", broken)
    await store.record("conversation", {"c": TOKEN}, summary="one")
    assert _spool_logs(tmp_path / "keys") and store._rewrap_task is None
    monkeypatch.setattr(kw.Sealer, "_hybrid_wrap", real)
    store._sealer._hybrid_retry_at = 0.0
    await store.record("conversation", {"c": TOKEN}, summary="two")
    await asyncio.wait_for(store.wait_background(), 20)
    assert not _spool_logs(tmp_path / "keys")  # without a restart or a call
    for line in jsonl_lines(tmp_path / "archive"):
        assert (await store.reveal(json.loads(line)))["data"]["c"] == TOKEN
    await store.close()


@pytest.mark.asyncio
async def test_a_summary_with_a_split_surrogate_pair_before_the_secret_opens(kw, tmp_path):
    store = _store(tmp_path)
    await store.init()
    try:
        await store.record("conversation", {"c": "x"}, summary="\ud83d\ude00 " + TOKEN)
        rec = last_record(tmp_path / "archive")
        assert TOKEN not in json.dumps(rec)
        assert (await store.reveal(rec))["summary"] == "\U0001f600 " + TOKEN
    finally:
        await store.close()
