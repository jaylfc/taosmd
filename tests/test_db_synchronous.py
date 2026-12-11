"""Durability pins for the archive write path.

(a) ``PRAGMA synchronous`` on :func:`taosmd._db.connect` is pinned to its
    origin/master value (2 = FULL): WAL is enabled but synchronous is not
    touched, this change does not alter any SQLite PRAGMA.
(b) :meth:`ArchiveStore.record` fsyncs the JSONL archive exactly once per
    record (monkeypatched ``os.fsync`` in ``taosmd.archive``).
(c) fsync refusals with errno EINVAL / ENOTSUP (filesystems without fsync
    support) are logged and swallowed: record() does not raise.
(d) any other fsync OSError (disk full, I/O error) propagates: record() raises.
"""

from __future__ import annotations

import errno
import os

import pytest

from taosmd import _db
from taosmd.archive import ArchiveStore


def test_connect_synchronous_unchanged_from_master(tmp_path):
    """Pin the current value so any future PRAGMA change is caught."""
    db_path = tmp_path / "synchronous_pin.db"
    conn = _db.connect(db_path)
    try:
        value = conn.execute("PRAGMA synchronous").fetchone()[0]
    finally:
        conn.close()
    assert value == 2, f"expected synchronous=2 (FULL), got {value}"


def _fresh_arc(tmp_path):
    return ArchiveStore(
        archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db")
    )


@pytest.mark.asyncio
async def test_record_calls_fsync_once_per_record(tmp_path, monkeypatch):
    real_fsync = os.fsync
    calls = []

    def counting_fsync(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    await arc.record(
        event_type="conversation", data={"text": "one"}, agent_name="a"
    )
    await arc.record(
        event_type="conversation", data={"text": "two"}, agent_name="a"
    )
    assert len(calls) == 2, f"expected one fsync per record, got {len(calls)}"


@pytest.mark.asyncio
async def test_record_swallows_einval_fsync(tmp_path, monkeypatch):
    def refusing_fsync(fd):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr("taosmd.archive.os.fsync", refusing_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    rid = await arc.record(
        event_type="conversation", data={"text": "einval"}, agent_name="a"
    )
    assert rid >= 0


@pytest.mark.asyncio
async def test_record_raises_enospc_fsync(tmp_path, monkeypatch):
    def refusing_fsync(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("taosmd.archive.os.fsync", refusing_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    with pytest.raises(OSError) as exc:
        await arc.record(
            event_type="conversation", data={"text": "enospc"}, agent_name="a"
        )
    assert exc.value.errno == errno.ENOSPC
