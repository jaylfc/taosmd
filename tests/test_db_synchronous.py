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
    day additionally fsyncs the new file's parent directory."""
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
    assert dir_calls == 1, f"expected one directory fsync for the new day, got {dir_calls}"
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
    real_fsync = os.fsync
    dir_attempts = 0

    def counting_fsync(fd):
        nonlocal dir_attempts
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            dir_attempts += 1
            if dir_attempts == 1:
                raise OSError(errno.EIO, "input/output error")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()
    rid1 = await arc.record(
        event_type="conversation", data={"text": "one"}, agent_name="a"
    )
    assert rid1 >= 0, "first record must succeed even though directory sync failed"
    assert dir_attempts == 1, (
        f"expected one failed directory sync attempt after the first record, got {dir_attempts}"
    )
    rid2 = await arc.record(
        event_type="conversation", data={"text": "two"}, agent_name="a"
    )
    assert rid2 >= 0, "second record must succeed once the retried directory sync works"
    assert dir_attempts == 2, (
        f"expected the retried directory sync to succeed on the second attempt, got {dir_attempts}"
    )


@pytest.mark.asyncio
async def test_record_retries_pending_directory_sync_across_month_boundary(tmp_path, monkeypatch):
    """A failed directory sync for 2024/01 stays pending across a month boundary.
    When the next record lands in 2024/02, the 2024/01 sync is retried (and
    succeeds). Both directories end up synced. The record itself still succeeds
    because the line is written and fsynced regardless."""
    real_fsync = os.fsync
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync(fd):
        nonlocal dir_attempts_by_path
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            # Get the directory path from the fd
            dir_path = os.readlink(f"/proc/self/fd/{fd}")
            dir_attempts_by_path[dir_path] = dir_attempts_by_path.get(dir_path, 0) + 1
            # Fail the first attempt for 2024/01 directory
            if "2024/01" in dir_path and dir_attempts_by_path[dir_path] == 1:
                raise OSError(errno.EIO, "input/output error")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()

    # First record in 2024/01 - directory sync fails
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1704067200.0)  # 2024-01-01 00:00:00 UTC
        rid1 = await arc.record(
            event_type="conversation", data={"text": "jan"}, agent_name="a"
        )
    assert rid1 >= 0, "first record must succeed even though directory sync failed"
    jan_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "01"), 0)
    assert jan_attempts == 1, f"expected one failed directory sync for 2024/01, got {jan_attempts}"

    # Second record in 2024/02 - should retry 2024/01 sync
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1706745600.0)  # 2024-02-01 00:00:00 UTC
        rid2 = await arc.record(
            event_type="conversation", data={"text": "feb"}, agent_name="a"
        )
    assert rid2 >= 0, "second record must succeed"
    # The 2024/01 sync should have been retried (now 2 attempts)
    jan_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "01"), 0)
    assert jan_attempts == 2, f"expected the retried directory sync for 2024/01 to be attempted, got {jan_attempts}"
    # The 2024/02 sync should also have been attempted once
    feb_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "02"), 0)
    assert feb_attempts == 1, f"expected directory sync for 2024/02 to be attempted once, got {feb_attempts}"


@pytest.mark.asyncio
async def test_record_retries_pending_directory_sync_across_year_boundary(tmp_path, monkeypatch):
    """A failed directory sync for 2024/12 stays pending across a year boundary.
    When the next record lands in 2025/01, the 2024/12 sync is retried (and
    succeeds). Both directories end up synced."""
    real_fsync = os.fsync
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync(fd):
        nonlocal dir_attempts_by_path
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            dir_path = os.readlink(f"/proc/self/fd/{fd}")
            dir_attempts_by_path[dir_path] = dir_attempts_by_path.get(dir_path, 0) + 1
            # Fail the first attempt for 2024/12 directory
            if "2024/12" in dir_path and dir_attempts_by_path[dir_path] == 1:
                raise OSError(errno.EIO, "input/output error")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()

    # First record in 2024/12 - directory sync fails
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1733011200.0)  # 2024-12-01 00:00:00 UTC
        rid1 = await arc.record(
            event_type="conversation", data={"text": "dec"}, agent_name="a"
        )
    assert rid1 >= 0
    dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
    assert dec_attempts == 1, f"expected one failed directory sync for 2024/12, got {dec_attempts}"

    # Second record in 2025/01 - should retry 2024/12 sync
    with monkeypatch.context() as m:
        m.setattr("time.time", lambda: 1735689600.0)  # 2025-01-01 00:00:00 UTC
        rid2 = await arc.record(
            event_type="conversation", data={"text": "jan25"}, agent_name="a"
        )
    assert rid2 >= 0
    # The 2024/12 sync should have been retried (now 2 attempts)
    dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
    assert dec_attempts == 2, f"expected the retried directory sync for 2024/12 to be attempted, got {dec_attempts}"
    # The 2025/01 sync should also have been attempted once
    jan25_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2025" / "01"), 0)
    assert jan25_attempts == 1, f"expected directory sync for 2025/01 to be attempted once, got {jan25_attempts}"


@pytest.mark.asyncio
async def test_directory_sync_open_failure_warns_once_across_records(tmp_path, monkeypatch, caplog):
    """A directory open failure (EACCES) logs a warning at most once per directory
    until it succeeds, across multiple records."""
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
        # First record - directory open fails, should warn once
        rid1 = await arc.record(
            event_type="conversation", data={"text": "one"}, agent_name="a"
        )
        assert rid1 >= 0
        assert file_calls == 1

        # Second record - directory open still fails, should NOT warn again
        rid2 = await arc.record(
            event_type="conversation", data={"text": "two"}, agent_name="a"
        )
        assert rid2 >= 0
        assert file_calls == 2

        # Third record - directory open still fails, should NOT warn again
        rid3 = await arc.record(
            event_type="conversation", data={"text": "three"}, agent_name="a"
        )
        assert rid3 >= 0
        assert file_calls == 3

    # Exactly one warning for the directory across all three records
    dir_warnings = [
        r for r in caplog.records
        if "directory" in r.getMessage().lower()
        and str(arc._archive_dir) in r.getMessage()
    ]
    assert len(dir_warnings) == 1, (
        f"expected exactly one directory warning across 3 records, got {len(dir_warnings)}: "
        f"{[r.getMessage() for r in dir_warnings]}"
    )


@pytest.mark.asyncio
async def test_directory_sync_fsync_failure_warns_once_across_records(tmp_path, monkeypatch, caplog):
    """A directory fsync failure (EIO) logs a warning at most once per directory
    until it succeeds, across multiple records."""
    real_fsync = os.fsync
    dir_attempts = 0

    def counting_fsync(fd):
        nonlocal dir_attempts
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            dir_attempts += 1
            # Always fail for this directory
            raise OSError(errno.EIO, "input/output error")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.archive"):
        # First record - directory fsync fails, should warn once
        rid1 = await arc.record(
            event_type="conversation", data={"text": "one"}, agent_name="a"
        )
        assert rid1 >= 0
        assert dir_attempts == 1

        # Second record - directory fsync still fails, should NOT warn again
        rid2 = await arc.record(
            event_type="conversation", data={"text": "two"}, agent_name="a"
        )
        assert rid2 >= 0
        assert dir_attempts == 2

        # Third record - directory fsync still fails, should NOT warn again
        rid3 = await arc.record(
            event_type="conversation", data={"text": "three"}, agent_name="a"
        )
        assert rid3 >= 0
        assert dir_attempts == 3

    # Exactly one warning for the directory across all three records
    dir_warnings = [
        r for r in caplog.records
        if "directory" in r.getMessage().lower()
        and str(arc._archive_dir) in r.getMessage()
    ]
    assert len(dir_warnings) == 1, (
        f"expected exactly one directory warning across 3 records, got {len(dir_warnings)}: "
        f"{[r.getMessage() for r in dir_warnings]}"
    )


@pytest.mark.asyncio
async def test_directory_sync_warns_once_across_year_boundary(tmp_path, monkeypatch, caplog):
    """A failed directory sync for 2024/12 warns once, and the warning is not
    repeated when the retry happens across a year boundary (2025/01)."""
    real_fsync = os.fsync
    dir_attempts_by_path: dict[str, int] = {}

    def counting_fsync(fd):
        nonlocal dir_attempts_by_path
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        except OSError:
            is_dir = False
        if is_dir:
            dir_path = os.readlink(f"/proc/self/fd/{fd}")
            dir_attempts_by_path[dir_path] = dir_attempts_by_path.get(dir_path, 0) + 1
            # Fail the first attempt for 2024/12 directory
            if "2024/12" in dir_path and dir_attempts_by_path[dir_path] == 1:
                raise OSError(errno.EIO, "input/output error")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", counting_fsync)

    arc = _fresh_arc(tmp_path)
    await arc.init()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="taosmd.archive"):
        # First record in 2024/12 - directory sync fails, should warn once
        with monkeypatch.context() as m:
            m.setattr("time.time", lambda: 1733011200.0)  # 2024-12-01 00:00:00 UTC
            rid1 = await arc.record(
                event_type="conversation", data={"text": "dec"}, agent_name="a"
            )
        assert rid1 >= 0
        dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
        assert dec_attempts == 1

        # Second record in 2025/01 - should retry 2024/12 sync (now succeeds), should NOT warn again
        with monkeypatch.context() as m:
            m.setattr("time.time", lambda: 1735689600.0)  # 2025-01-01 00:00:00 UTC
            rid2 = await arc.record(
                event_type="conversation", data={"text": "jan25"}, agent_name="a"
            )
        assert rid2 >= 0
        dec_attempts = dir_attempts_by_path.get(str(tmp_path / "a" / "2024" / "12"), 0)
        assert dec_attempts == 2  # retried and succeeded

    # Exactly one warning for the 2024/12 directory across the year boundary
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
