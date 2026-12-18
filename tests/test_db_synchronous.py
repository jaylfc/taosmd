"""Durability pins for the archive write path.

(a) ``PRAGMA synchronous`` on :func:`taosmd._db.connect` is pinned to its
    origin/master value (2 = FULL): WAL is enabled but synchronous is not
    touched, this change does not alter any SQLite PRAGMA.
(b) :meth:`ArchiveStore.record` fsyncs the JSONL archive once per record; the
    first record of a day additionally fsyncs the new file's parent directory
    (monkeypatched ``os.fsync`` in ``taosmd.archive``).
(c) fsync refusals with errno EINVAL / ENOTSUP (filesystems without fsync
    support) are logged and swallowed: record() does not raise.
(d) any other fsync OSError (disk full, I/O error) propagates: record() raises.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
from pathlib import Path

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
    """record() fsyncs the JSONL archive once per record; the first record of a
    day additionally fsyncs the new file's parent directory and, when new, its
    ancestor directories (year and archive root on a fresh archive)."""
    real_fsync = os.fsync
    file_calls = 0
    dir_calls = 0
    # An fstat failure is counted as 'unknown', never as a file fsync.
    unknown_calls = 0

    def counting_fsync(fd):
        nonlocal file_calls, dir_calls, unknown_calls
        try:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                dir_calls += 1
            else:
                file_calls += 1
        except OSError:
            unknown_calls += 1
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
    assert file_calls == 2, f"expected one archive-file fsync per record, got {file_calls}"
    if getattr(os, "O_DIRECTORY", None) is None:
        assert dir_calls == 0, f"expected directory fsync to be skipped, got {dir_calls}"
    else:
        assert dir_calls == 3, (
            f"expected one directory fsync for the month, year, and archive root on a new day, got {dir_calls}"
        )
    assert unknown_calls == 0, f"expected no fstat failures, got {unknown_calls}"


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


@pytest.mark.asyncio
async def test_record_succeeds_without_o_directory(tmp_path, monkeypatch):
    """os.O_DIRECTORY is Unix-only. Without it (Windows) directory fsync is
    skipped and record still succeeds: the line is written and fsynced."""
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)

    real_fsync = os.fsync
    file_calls = 0
    dir_calls = 0

    def counting_fsync(fd):
        nonlocal file_calls, dir_calls
        try:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                dir_calls += 1
            else:
                file_calls += 1
        except OSError:
            pass
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    rid = await arc.record(
        event_type="conversation", data={"text": "no-o-directory"}, agent_name="a"
    )
    assert rid >= 0
    assert file_calls == 1, f"expected the archive line to be fsynced, got {file_calls}"
    assert dir_calls == 0, f"expected directory fsync to be skipped, got {dir_calls}"


_UNSUPPORTED_DIR_ERRNOS = tuple(
    e
    for e in (errno.EINVAL, errno.EBADF, getattr(errno, "ENOTSUP", None))
    if e is not None
)


@pytest.mark.asyncio
@pytest.mark.parametrize("errno_value", _UNSUPPORTED_DIR_ERRNOS)
async def test_directory_sync_open_unsupported_errno_skipped_quietly(
    tmp_path, monkeypatch, caplog, errno_value
):
    """os.open of the directory failing with EINVAL, EBADF or ENOTSUP is
    skipped quietly: no warning, and record still succeeds."""
    real_open = os.open

    def fake_open(*args, **kwargs):
        path = args[0]
        if os.path.isdir(path):
            raise OSError(errno_value, "Invalid argument")
        return real_open(*args, **kwargs)

    monkeypatch.setattr("taosmd.archive.os.open", fake_open)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.archive"):
        rid = await arc.record(
            event_type="conversation", data={"text": "unsupported"}, agent_name="a"
        )
    assert rid >= 0
    assert not any(
        "directory" in rec.getMessage().lower() for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_directory_sync_open_other_errno_warns_and_record_succeeds(
    tmp_path, monkeypatch, caplog
):
    """os.open of the directory failing with any other errno (EACCES) logs a
    warning naming the directory, but record still succeeds: the line is
    written and fsynced by the rest of record()."""
    real_open = os.open
    real_fsync = os.fsync
    file_calls = 0

    def fake_open(*args, **kwargs):
        path = args[0]
        if os.path.isdir(path):
            raise OSError(errno.EACCES, "Permission denied")
        return real_open(*args, **kwargs)

    def counting_fsync(fd):
        nonlocal file_calls
        try:
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                file_calls += 1
        except OSError:
            pass
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.open", fake_open)
    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.archive"):
        rid = await arc.record(
            event_type="conversation", data={"text": "eacces"}, agent_name="a"
        )
    assert rid >= 0
    assert file_calls == 1, f"expected the archive line to be fsynced, got {file_calls}"
    assert any(
        "directory" in rec.getMessage().lower()
        and str(arc._archive_dir) in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_record_retries_pending_directory_sync_after_eio(tmp_path, monkeypatch):
    """A failed directory sync (EIO) stays pending and is retried on the next
    record that writes to the file, instead of being marked done. The record
    itself still succeeds because the line is written and fsynced regardless."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    dir_attempts_by_path: dict[str, int] = {}
    target = str(tmp_path / "a" / "2023" / "11")

    def counting_fsync_dir_once(dir_path):
        key = str(dir_path)
        dir_attempts_by_path[key] = dir_attempts_by_path.get(key, 0) + 1
        if key == target and dir_attempts_by_path[key] == 1:
            return False
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(counting_fsync_dir_once))
    monkeypatch.setattr("time.time", lambda: 1_700_000_000.0)  # 2023-11-14 UTC

    arc = _fresh_arc(tmp_path)
    await arc.init()
    rid1 = await arc.record(
        event_type="conversation", data={"text": "one"}, agent_name="a"
    )
    assert rid1 >= 0, "first record must succeed even though directory sync failed"
    assert dir_attempts_by_path.get(target, 0) == 1, (
        f"expected one failed directory sync attempt for {target}, got {dir_attempts_by_path.get(target, 0)}"
    )
    assert target in {str(p) for p in arc._dir_sync_pending}
    rid2 = await arc.record(
        event_type="conversation", data={"text": "two"}, agent_name="a"
    )
    assert rid2 >= 0, "second record must succeed once the retried directory sync works"
    assert dir_attempts_by_path.get(target, 0) == 2, (
        f"expected the retried directory sync to succeed on the second attempt, got {dir_attempts_by_path.get(target, 0)}"
    )
    assert arc._dir_sync_pending == set()


@pytest.mark.asyncio
async def test_record_retries_pending_directory_sync_across_month_boundary(tmp_path, monkeypatch):
    """A failed directory sync for 2024/01 stays pending across a month boundary.
    When the next record lands in 2024/02, the 2024/01 sync is retried (and
    succeeds). Both directories end up synced. The record itself still succeeds
    because the line is written and fsynced regardless."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync_dir_once(dir_path):
        key = str(dir_path)
        dir_attempts_by_path[key] = dir_attempts_by_path.get(key, 0) + 1
        if key.endswith(os.path.join("2024", "01")) and dir_attempts_by_path[key] == 1:
            return False
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(counting_fsync_dir_once))

    arc = _fresh_arc(tmp_path)
    await arc.init()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1704067200.0)  # 2024-01-01 00:00:00 UTC
        rid1 = await arc.record(
            event_type="conversation", data={"text": "jan"}, agent_name="a"
        )
    assert rid1 >= 0, "first record must succeed even though directory sync failed"
    jan_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "01"), 0)
    assert jan_attempts == 1, f"expected one failed directory sync for 2024/01, got {jan_attempts}"

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1706745600.0)  # 2024-02-01 00:00:00 UTC
        rid2 = await arc.record(
            event_type="conversation", data={"text": "feb"}, agent_name="a"
        )
    assert rid2 >= 0, "second record must succeed"
    jan_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "01"), 0)
    assert jan_attempts == 2, f"expected the retried directory sync for 2024/01 to be attempted, got {jan_attempts}"
    feb_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "02"), 0)
    assert feb_attempts == 1, f"expected directory sync for 2024/02 to be attempted once, got {feb_attempts}"


@pytest.mark.asyncio
async def test_record_retries_pending_directory_sync_across_year_boundary(tmp_path, monkeypatch):
    """A failed directory sync for 2024/12 stays pending across a year boundary.
    When the next record lands in 2025/01, the 2024/12 sync is retried (and
    succeeds). Both directories end up synced."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync_dir_once(dir_path):
        key = str(dir_path)
        dir_attempts_by_path[key] = dir_attempts_by_path.get(key, 0) + 1
        if key.endswith(os.path.join("2024", "12")) and dir_attempts_by_path[key] == 1:
            return False
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(counting_fsync_dir_once))

    arc = _fresh_arc(tmp_path)
    await arc.init()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1733011200.0)  # 2024-12-01 00:00:00 UTC
        rid1 = await arc.record(
            event_type="conversation", data={"text": "dec"}, agent_name="a"
        )
    assert rid1 >= 0
    dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
    assert dec_attempts == 1, f"expected one failed directory sync for 2024/12, got {dec_attempts}"

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1735689600.0)  # 2025-01-01 00:00:00 UTC
        rid2 = await arc.record(
            event_type="conversation", data={"text": "jan25"}, agent_name="a"
        )
    assert rid2 >= 0
    dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
    assert dec_attempts == 2, f"expected the retried directory sync for 2024/12 to be attempted, got {dec_attempts}"
    jan25_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2025" / "01"), 0)
    assert jan25_attempts == 1, f"expected directory sync for 2025/01 to be attempted once, got {jan25_attempts}"


@pytest.mark.asyncio
async def test_new_month_fsyncs_month_and_year_and_clears_pending(tmp_path, monkeypatch):
    """The first record of a new month fsyncs the month and year directories.
    After success the pending set is empty."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    synced: list[str] = []

    def recording_fsync_dir_once(dir_path):
        synced.append(str(dir_path))
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(recording_fsync_dir_once))

    arc = _fresh_arc(tmp_path)
    await arc.init()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1704067200.0)  # 2024-01-01 00:00:00 UTC
        await arc.record(event_type="conversation", data={"text": "jan"}, agent_name="a")
    synced.clear()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1706745600.0)  # 2024-02-01 00:00:00 UTC
        await arc.record(event_type="conversation", data={"text": "feb"}, agent_name="a")

    assert str(tmp_path / "a" / "2024" / "02") in synced
    assert str(tmp_path / "a" / "2024") in synced
    assert arc._dir_sync_pending == set()


@pytest.mark.asyncio
async def test_new_year_fsyncs_month_year_and_archive_root_and_clears_pending(tmp_path, monkeypatch):
    """The first record of a new year fsyncs the month, year, and archive root.
    After success the pending set is empty."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    synced: list[str] = []

    def recording_fsync_dir_once(dir_path):
        synced.append(str(dir_path))
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(recording_fsync_dir_once))

    arc = _fresh_arc(tmp_path)
    await arc.init()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1733011200.0)  # 2024-12-01 00:00:00 UTC
        await arc.record(event_type="conversation", data={"text": "dec"}, agent_name="a")
    synced.clear()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1735689600.0)  # 2025-01-01 00:00:00 UTC
        await arc.record(event_type="conversation", data={"text": "jan25"}, agent_name="a")

    assert str(tmp_path / "a" / "2025" / "01") in synced
    assert str(tmp_path / "a" / "2025") in synced
    assert str(tmp_path / "a") in synced
    assert arc._dir_sync_pending == set()


@pytest.mark.asyncio
async def test_directory_sync_warns_once_across_year_boundary(tmp_path, monkeypatch, caplog):
    """A failed directory sync for 2024/12 warns once, and the warning is not
    repeated when the retry happens across a year boundary (2025/01)."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync_dir_once(dir_path):
        key = str(dir_path)
        dir_attempts_by_path[key] = dir_attempts_by_path.get(key, 0) + 1
        if key.endswith(os.path.join("2024", "12")) and dir_attempts_by_path[key] == 1:
            return False
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(ArchiveStore, "_fsync_dir_once", staticmethod(counting_fsync_dir_once))

    arc = _fresh_arc(tmp_path)
    await arc.init()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.archive"):
        with monkeypatch.context() as m:
            m.setattr("time.time", lambda: 1733011200.0)  # 2024-12-01 00:00:00 UTC
            rid1 = await arc.record(
                event_type="conversation", data={"text": "dec"}, agent_name="a"
            )
        assert rid1 >= 0
        dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
        assert dec_attempts == 1

        with monkeypatch.context() as m:
            m.setattr("time.time", lambda: 1735689600.0)  # 2025-01-01 00:00:00 UTC
            rid2 = await arc.record(
                event_type="conversation", data={"text": "jan25"}, agent_name="a"
            )
        assert rid2 >= 0
        dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
        assert dec_attempts == 2

    dir_warnings = [
        r for r in caplog.records
        if "directory" in r.getMessage().lower()
        and "2024" in r.getMessage()
        and "12" in r.getMessage()
    ]
    assert len(dir_warnings) == 1, (
        f"expected exactly one directory warning for 2024/12 across year boundary, got {len(dir_warnings)}: "
        f"{[r.getMessage() for r in dir_warnings]}"
    )


@pytest.mark.asyncio
async def test_directory_walk_stops_at_archive_root(tmp_path, monkeypatch):
    """The ancestor walk stops at the archive root: it never stats anything at
    or above the archive root's parent, and queues nothing outside the archive
    tree for directory sync (see taosmd/archive.py:430)."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    arc = _fresh_arc(tmp_path)
    await arc.init()

    real_exists = Path.exists
    checked: list[str] = []

    def spy_exists(self):
        checked.append(str(self))
        return real_exists(self)

    real_fsync_dir_once = ArchiveStore._fsync_dir_once
    synced: list[str] = []

    def recording_fsync_dir_once(dir_path):
        synced.append(str(dir_path))
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(Path, "exists", spy_exists)
    monkeypatch.setattr(
        ArchiveStore, "_fsync_dir_once", staticmethod(recording_fsync_dir_once)
    )

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1_700_000_000.0)  # 2023-11-14 UTC
        await arc.record(
            event_type="conversation", data={"text": "one"}, agent_name="a"
        )

    monkeypatch.setattr(Path, "exists", real_exists)

    root_parent = str(arc._archive_dir.parent)

    def above_root_parent(path_str: str) -> bool:
        return path_str != root_parent and not path_str.startswith(root_parent + os.sep)

    above = [p for p in checked if above_root_parent(p)]
    assert not above, f"exists() called above archive root's parent: {above}"

    queued_outside = [p for p in synced if above_root_parent(p)]
    assert not queued_outside, f"directory sync queued outside archive tree: {queued_outside}"


@pytest.mark.asyncio
async def test_second_record_same_day_adds_zero_directory_fsyncs(tmp_path, monkeypatch):
    """A second record on the SAME day adds zero directory fsyncs: only the
    first record of a day fsyncs the new file's parent directory and its
    ancestors up to the archive root."""
    if getattr(os, "O_DIRECTORY", None) is None:
        pytest.skip("directory-handle fsync is not supported on this platform")

    real_fsync = os.fsync
    dir_calls = 0

    def counting_fsync(fd):
        nonlocal dir_calls
        try:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                dir_calls += 1
        except OSError:
            pass
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1_700_000_000.0)  # 2023-11-14 UTC
        await arc.record(
            event_type="conversation", data={"text": "one"}, agent_name="a"
        )
    first_dir_calls = dir_calls
    assert first_dir_calls >= 1, "first record of the day must fsync directories"

    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1_700_000_000.0)  # same day
        await arc.record(
            event_type="conversation", data={"text": "two"}, agent_name="a"
        )
    second_dir_calls = dir_calls - first_dir_calls

    assert second_dir_calls == 0, (
        f"expected zero directory fsyncs for a same-day second record, got {second_dir_calls}"
    )
