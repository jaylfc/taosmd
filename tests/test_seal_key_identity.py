"""A new wrap is read back before its line is written, and a store never seals to a
second install key while the first one may come back."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
from pathlib import Path

import pytest

from taosmd.archive import ArchiveStore

from ._seal_support import TOKEN, jsonl_lines, keywrap_module


@pytest.fixture
def kw():
    mod = keywrap_module()
    if not mod._mlkem_supported():
        pytest.skip("this cryptography build has no ML-KEM")
    mod._DIRS_UNSYNCED.clear()
    yield mod
    mod._DIRS_UNSYNCED.clear()


def _store(d):
    return ArchiveStore(archive_dir=d / "archive", index_path=d / "archive-index.db")


async def _rec(store, text):
    return await store.record("conversation", {"c": text}, summary="s")


async def _texts(store, d):
    return [(await store.reveal(json.loads(x)))["data"]["c"] for x in jsonl_lines(d / "archive")]


def _damage(monkeypatch, kw, which):
    """Change one character of a new wrap on its way to the ``which`` logs."""
    real = kw._append_lines

    def bad(path, entries):
        real(path, entries)
        if path.name.startswith("spool-") in which:
            raw = bytearray(Path(path).read_bytes())
            i = raw.rfind(b'"wrapped_dek":"') + 40
            raw[i] = 65 if raw[i] != 65 else 66
            Path(path).write_bytes(raw)

    monkeypatch.setattr(kw, "_append_lines", bad)


@pytest.mark.asyncio
async def test_a_damaged_hybrid_wrap_falls_to_the_spool(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    await _rec(store, "one " + TOKEN)
    (log,) = (tmp_path / "keys" / "wraps").glob("*.jsonl")
    before = log.read_bytes()
    with monkeypatch.context() as m:
        _damage(m, kw, {False})
        await _rec(store, "two " + TOKEN)
    assert log.read_bytes() == before  # the damaged entry was cut off again
    assert store.sealing_status()["counts"]["spooled"] == 1
    assert await _texts(store, tmp_path) == ["one " + TOKEN, "two " + TOKEN]
    await store.close()


@pytest.mark.asyncio
async def test_when_no_wrap_reads_back_the_line_says_so(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    _damage(monkeypatch, kw, {True, False})
    await _rec(store, TOKEN)
    (line,) = jsonl_lines(tmp_path / "archive")
    assert json.loads(line)["sealing"] == "unavailable" and TOKEN not in line
    assert not list((tmp_path / "keys" / "wraps").glob("*.jsonl"))
    await store.close()


async def _moved_away(tmp_path):
    """A store with one sealed record whose keys/ folder was left out of the copy."""
    store = _store(tmp_path)
    await store.init()
    await _rec(store, "old " + TOKEN)
    await store.close()
    shutil.move(str(tmp_path / "keys"), str(tmp_path / "saved"))


@pytest.mark.asyncio
async def test_keys_put_back_late_lose_nothing_and_the_spool_drains(kw, tmp_path):
    await _moved_away(tmp_path)
    store = _store(tmp_path)
    await store.init()
    assert (store.sealing_status()["state"], store.sealing_status()["reason"]) == ("spooled", "key_replaced")
    await _rec(store, "new " + TOKEN)
    assert not (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).exists()
    await store.close()
    shutil.copytree(tmp_path / "saved", tmp_path / "keys", dirs_exist_ok=True)
    store = _store(tmp_path)
    await store.init()
    await store.wait_background()
    assert await _texts(store, tmp_path) == ["old " + TOKEN, "new " + TOKEN]
    assert store.sealing_status()["spooled_entries"] == 0
    await store.close()


@pytest.mark.asyncio
async def test_another_installs_key_is_not_sealed_to(kw, tmp_path):
    await _moved_away(tmp_path)
    other = kw.Sealer(tmp_path / "keys")
    other.open()
    other.wrap(b"o" * 32, "other")
    store = _store(tmp_path)
    await store.init()
    assert store.sealing_status()["reason"] == "key_replaced"
    await _rec(store, "new " + TOKEN)
    assert store.sealing_status()["counts"]["spooled"] == 1
    await store.close()


@pytest.mark.asyncio
async def test_a_new_key_is_made_only_when_it_is_accepted(kw, tmp_path):
    await _moved_away(tmp_path)
    store = _store(tmp_path)
    await store.init()
    old = store._read_install_key_id()
    await _rec(store, "a " + TOKEN)
    assert await store.accept_install_key() == old
    await _rec(store, "b " + TOKEN)
    await store.wait_background()
    status = store.sealing_status()
    assert status["state"] == "ready" and status["spooled_entries"] == 0
    assert store._read_install_key_id() not in (None, old)
    lines = [json.loads(x) for x in jsonl_lines(tmp_path / "archive")]
    assert [(await store.reveal(x))["data"]["c"] for x in lines[1:]] == ["a " + TOKEN, "b " + TOKEN]
    with pytest.raises(KeyError):
        await store.reveal(lines[0])
    await store.close()


@pytest.mark.asyncio
async def test_the_key_id_is_noted_for_a_second_open_store_and_after_a_drain(kw, monkeypatch, tmp_path):
    first, second = _store(tmp_path), _store(tmp_path)
    await first.init()
    await second.init()
    await _rec(first, TOKEN)
    await first.close()
    shutil.move(str(tmp_path / "keys"), str(tmp_path / "saved"))
    await _rec(second, TOKEN)  # opened before any key existed
    assert not (tmp_path / "keys" / kw.PRIVATE_KEY_FILE).exists()
    await second.close()

    d = tmp_path / "drained"
    store = _store(d)
    with monkeypatch.context() as m:
        m.setattr(kw, "_mlkem_supported", lambda: False)
        await store.init()
        await _rec(store, TOKEN)
        await store.close()
    store = _store(d)
    await store.init()  # the drain makes the key; no record with a secret follows
    await store.wait_background()
    assert store._read_install_key_id() == store._sealer.kid is not None
    await store.close()


@pytest.mark.skipif(os.name != "posix", reason="directory sync is POSIX only")
@pytest.mark.asyncio
async def test_a_failed_directory_sync_is_counted(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = os.fsync
    wraps = tmp_path / "keys" / "wraps"

    def fsync(fd):
        if wraps.is_dir() and os.path.samestat(os.fstat(fd), os.stat(wraps)):
            raise OSError(errno.EIO, "injected")
        return real(fd)

    with monkeypatch.context() as m:
        m.setattr(kw.os, "fsync", fsync)
        await _rec(store, TOKEN)
    assert store.sealing_status()["unsynced_key_dirs"] == 1
    assert store.sealing_summary()["unsynced_key_dirs"] == 1
    kw._fsync_dir(tmp_path / "keys")
    assert store.sealing_summary()["unsynced_key_dirs"] == 0
    await store.close()


@pytest.mark.asyncio
async def test_no_background_rewrap_starts_once_close_has_begun(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    real = store.rewrap_spool

    async def during_close(budget=None):
        store._sealer.drain_due = True  # a record that finishes while close() drains
        store._drain_if_due()
        assert store._rewrap_task is None
        return await real(budget=budget)

    monkeypatch.setattr(store, "rewrap_spool", during_close)
    await asyncio.wait_for(store.close(), 20)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["both_files_gone", "private_gone", "private_damaged", "another_key"])
async def test_accept_works_when_only_the_key_files_are_lost(kw, tmp_path, case):
    keys = tmp_path / "keys"
    store = _store(tmp_path)
    await store.init()
    await _rec(store, "old " + TOKEN)
    old = store._sealer.kid
    await store.close()
    old_log = (keys / "wraps" / f"{old}.jsonl").read_bytes()
    if case == "private_damaged":
        (keys / kw.PRIVATE_KEY_FILE).write_text("{}")
    else:
        (keys / kw.PRIVATE_KEY_FILE).unlink()
        if case != "private_gone":
            (keys / kw.PUBLIC_KEY_FILE).unlink()
    if case == "another_key":
        other = kw.Sealer(tmp_path / "other")
        other.open()
        other.wrap(b"o" * 32, "o")
        for n in (kw.PRIVATE_KEY_FILE, kw.PUBLIC_KEY_FILE):
            shutil.copy(tmp_path / "other" / n, keys / n)
    store = _store(tmp_path)
    await store.init()
    await _rec(store, "a " + TOKEN)
    assert store.sealing_status()["state"] == "spooled"
    assert await store.accept_install_key() == old
    await _rec(store, "b " + TOKEN)
    await store.wait_background()
    status = store.sealing_status()
    assert status["state"] == "ready" and status["spooled_entries"] == 0
    assert store._sealer.kid != old and (case != "another_key" or store._sealer.kid == other.kid)
    assert (keys / "wraps" / f"{old}.jsonl.given-up").read_bytes() == old_log
    if case == "private_damaged":
        assert (keys / f"{kw.PRIVATE_KEY_FILE}.given-up").read_text() == "{}"
    lines = [json.loads(x) for x in jsonl_lines(tmp_path / "archive")]
    assert [(await store.reveal(x))["data"]["c"] for x in lines[1:]] == ["a " + TOKEN, "b " + TOKEN]
    await store.close()


@pytest.mark.asyncio
async def test_accept_leaves_a_working_key_alone(kw, monkeypatch, tmp_path):
    store = _store(tmp_path)
    await store.init()
    await _rec(store, TOKEN)
    kid = store._sealer.kid
    assert await store.accept_install_key() is None
    assert store._read_install_key_id() == kid
    await store.close()
    # A library without ML-KEM cannot read a good key: that must not cost the key.
    monkeypatch.setattr(kw, "_mlkem_supported", lambda: False)
    store = _store(tmp_path)
    await store.init()
    with pytest.raises(RuntimeError):
        await store.accept_install_key()
    assert store._read_install_key_id() == kid and not list((tmp_path / "keys").rglob("*.given-up"))
    await store.close()
