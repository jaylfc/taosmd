"""Tests for the archive aggregation helpers used by the dashboard /stats."""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import stat
from pathlib import Path

import pytest

from taosmd.archive import ArchiveStore, _fts_match_query


@pytest.mark.asyncio
async def test_daily_counts_and_recent(tmp_path):
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    rid = await arc.record(event_type="conversation", data={"text": "hello"}, agent_name="a")
    assert rid >= 0, "conversation events should be recorded"

    counts = await arc.daily_counts(days=30)
    assert isinstance(counts, list)
    assert sum(d["count"] for d in counts) >= 1
    assert all(set(d) == {"date", "count"} for d in counts)

    recent = await arc.recent(limit=5)
    assert recent, "expected at least one recent event"
    assert set(recent[0]) == {"kind", "label", "ts"}
    assert recent[0]["kind"] == "conversation"
    assert "a" in recent[0]["label"]

    assert await arc.distinct_agents() == 1
    top = await arc.top_by("agent_name", limit=5)
    assert top and top[0]["name"] == "a" and top[0]["count"] >= 1
    with pytest.raises(ValueError):
        await arc.top_by("evil; DROP TABLE", limit=5)


@pytest.mark.asyncio
async def test_scope_filtering_and_list_memories(tmp_path):
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    await arc.record(event_type="conversation", data={"text": "user note one"}, agent_name="user")
    await arc.record(event_type="conversation", data={"text": "agent note"}, agent_name="bot")

    assert await arc.scoped_total() == 2
    assert await arc.scoped_total("user") == 1
    g_all = await arc.daily_counts(30)
    g_user = await arc.daily_counts(30, agent="user")
    assert sum(d["count"] for d in g_all) == 2
    assert sum(d["count"] for d in g_user) == 1

    mems = await arc.list_memories(agent="user", limit=10)
    assert len(mems) == 1
    assert mems[0]["agent"] == "user"
    assert "user note" in mems[0]["text"]
    assert set(mems[0]) == {"text", "agent", "kind", "ts"}
    assert len(await arc.list_memories(limit=10)) == 2


@pytest.mark.asyncio
async def test_compress_keeps_source_when_gz_is_corrupt(tmp_path, monkeypatch):
    """A truncated/corrupt .gz must NOT cause the raw .jsonl to be deleted.

    compress_old_files is the only code path that deletes raw archive data,
    so a short write or power cut after unlink would lose a day of transcripts.
    """
    import gzip
    import os
    import time

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    await arc.record(event_type="conversation", data={"text": "keep me"}, agent_name="a")

    jsonl = arc._archive_dir / "2026" / "11" / "08.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text('{"text": "keep me"}\n', encoding="utf-8")
    original_bytes = jsonl.read_bytes()
    os.utime(jsonl, (time.time() - 3 * 86400, time.time() - 3 * 86400))

    real_gzip_open = gzip.open

    class _CorruptGzipFile:
        """Wraps a real gzip file but drops the second half of writes."""

        def __init__(self, *args, **kwargs):
            self._fh = real_gzip_open(*args, **kwargs)
            self._dropped = False

        def __enter__(self):
            self._fh.__enter__()
            return self

        def __exit__(self, *exc):
            return self._fh.__exit__(*exc)

        def write(self, data):
            if not self._dropped:
                self._dropped = True
                self._fh.write(data[: len(data) // 2])
            # silently drop the rest, simulating a truncated write

        def __getattr__(self, name):
            return getattr(self._fh, name)

    monkeypatch.setattr("taosmd.archive.gzip.open", _CorruptGzipFile)

    result = await arc.compress_old_files(days_old=1)
    assert result == 0, "corrupt compression must not be counted"
    assert jsonl.exists(), "raw .jsonl must survive a corrupt .gz"
    assert jsonl.read_bytes() == original_bytes, "raw .jsonl bytes must be unchanged"
    assert not jsonl.with_suffix(".jsonl.gz").exists(), "no .gz must be left behind"


@pytest.mark.asyncio
async def test_compress_round_trip_ok(tmp_path):
    """A clean .gz round-trips byte-equal and the source .jsonl is removed."""
    import gzip
    import os
    import time

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    jsonl = arc._archive_dir / "2026" / "11" / "08.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text('{"text": "round trip"}\n', encoding="utf-8")
    original_bytes = jsonl.read_bytes()
    os.utime(jsonl, (time.time() - 3 * 86400, time.time() - 3 * 86400))

    result = await arc.compress_old_files(days_old=1)
    assert result == 1, "one file compressed"
    assert not jsonl.exists(), "raw .jsonl is removed after successful compression"
    gz_path = jsonl.with_suffix(".jsonl.gz")
    assert gz_path.exists(), "the .gz must exist"
    with gzip.open(gz_path, "rb") as fh:
        assert fh.read() == original_bytes, ".gz must decompress to the original bytes"


@pytest.mark.asyncio
async def test_compress_fsyncs_complete_gz(tmp_path, monkeypatch):
    """The fsync must happen AFTER the gzip trailer is written.

    On the base code the fsync runs inside the gzip context manager, before
    GzipFile.close() emits the 8-byte CRC/size trailer. The largest recorded
    regular-file fsync size will be 10 bytes short of the final .gz size.
    """
    import os
    import stat
    import time

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    jsonl = arc._archive_dir / "2026" / "11" / "08.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Write enough data to produce a visible gzip trailer difference
    payload = '{"text": "x" * 15000}\n'
    jsonl.write_text(payload, encoding="utf-8")
    os.utime(jsonl, (time.time() - 3 * 86400, time.time() - 3 * 86400))

    recorded_sizes: list[int] = []
    recorded_is_dir: list[bool] = []

    real_fsync = os.fsync

    def recording_fsync(fd):
        try:
            st = os.fstat(fd)
            recorded_sizes.append(st.st_size)
            recorded_is_dir.append(stat.S_ISDIR(st.st_mode))
        except OSError:
            pass
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", recording_fsync)

    result = await arc.compress_old_files(days_old=1)
    assert result == 1

    gz_path = jsonl.with_suffix(".jsonl.gz")
    assert gz_path.exists()
    final_size = gz_path.stat().st_size

    # Find the largest regular-file fsync size
    regular_sizes = [s for s, is_dir in zip(recorded_sizes, recorded_is_dir) if not is_dir]
    assert regular_sizes, "expected at least one regular-file fsync"
    max_regular_sync = max(regular_sizes)

    # On the base this fails: max_regular_sync == final_size - 10 (trailer missing)
    assert max_regular_sync == final_size, (
        f"largest regular-file fsync size {max_regular_sync} != final .gz size {final_size}; "
        "fsync ran before gzip trailer was written"
    )


@pytest.mark.asyncio
async def test_compress_dir_fsync_refused_still_compresses(tmp_path, monkeypatch, caplog):
    """A refused directory fsync must not cause a failure.

    On the base code the directory fsync sits in the same try block as the
    replace/unlink, so an OSError jumps to the failure branch AFTER os.replace
    has already created the final .gz. The .jsonl is kept, 0 is counted, a
    misleading 'verification failed' warning is logged, and every later run
    skips that day forever because the .gz exists.
    """
    import os
    import time

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    jsonl = arc._archive_dir / "2026" / "11" / "08.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = '{"text": "dir fsync refused"}\n'
    jsonl.write_text(payload, encoding="utf-8")
    original_bytes = jsonl.read_bytes()
    os.utime(jsonl, (time.time() - 3 * 86400, time.time() - 3 * 86400))

    real_fsync = os.fsync

    def refusing_fsync(fd):
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            raise OSError("directory fsync not supported")
        return real_fsync(fd)

    monkeypatch.setattr("taosmd.archive.os.fsync", refusing_fsync)

    with caplog.at_level(logging.WARNING):
        result = await arc.compress_old_files(days_old=1)

    assert result == 1, "compression should succeed even when dir fsync is refused"
    assert not jsonl.exists(), "raw .jsonl must be removed after successful compression"
    gz_path = jsonl.with_suffix(".jsonl.gz")
    assert gz_path.exists(), "the .gz must exist"
    with gzip.open(gz_path, "rb") as fh:
        assert fh.read() == original_bytes, ".gz must decompress to the original bytes"

    # No 'verification failed' warning should be logged
    verification_warnings = [r for r in caplog.records if "verification failed" in r.getMessage().lower()]
    assert not verification_warnings, f"unexpected verification failed warning: {verification_warnings}"


@pytest.mark.asyncio
async def test_compress_dir_os_open_raises_on_windows(tmp_path, monkeypatch):
    """On Windows opening a directory with os.open raises PermissionError.

    The bug: dir_fd = os.open(dir, os.O_RDONLY) sits OUTSIDE the try/except
    OSError around the directory fsync, so the exception escapes and the
    .jsonl is kept beside the .gz forever (since os.replace already happened).

    Fix: move the os.open inside the try (keep the close in a finally only
    when the open succeeded).

    Test: monkeypatch os.open in taosmd.archive to raise PermissionError for
    a directory path (os.path.isdir) and call through otherwise. compress_old_files
    returns 1, the .jsonl is gone, the .gz decompresses to the source bytes.
    """
    import os
    import time

    THREE_DAYS = 3 * 86400

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    jsonl = arc._archive_dir / "2026" / "11" / "08.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = '{"text": "windows dir open fails"}\n'
    jsonl.write_text(payload, encoding="utf-8")
    original_bytes = jsonl.read_bytes()
    os.utime(jsonl, (time.time() - THREE_DAYS, time.time() - THREE_DAYS))

    real_open = os.open

    def raising_open(path, flags, *args, **kwargs):
        # Raise PermissionError when trying to open a directory
        if os.path.isdir(path):
            raise PermissionError("Windows does not allow opening directories")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr("taosmd.archive.os.open", raising_open)

    result = await arc.compress_old_files(days_old=1)

    assert result == 1, "compression should succeed even when dir os.open raises"
    assert not jsonl.exists(), "raw .jsonl must be removed after successful compression"
    gz_path = jsonl.with_suffix(".jsonl.gz")
    assert gz_path.exists(), "the .gz must exist"
    with gzip.open(gz_path, "rb") as fh:
        assert fh.read() == original_bytes, ".gz must decompress to the original bytes"


@pytest.mark.asyncio
async def test_rebuild_uses_seq_ids_never_renumbers(tmp_path):
    """(a) Record N entries, delete the index db, rebuild: every id survives
    and every line's seq equals its id."""
    archive_dir = tmp_path / "archive"
    index_path = tmp_path / "archive-index.db"

    async def open_store():
        arc = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
        await arc.init()
        return arc

    arc = await open_store()
    ids = [
        await arc.record("conversation", {"text": f"record {i}"}, agent_name="a")
        for i in range(5)
    ]
    assert ids == [1, 2, 3, 4, 5]
    await arc.close()

    def raw_hashes():
        return {
            str(path): path.read_bytes()
            for path in sorted(archive_dir.rglob("*"))
            if path.is_file() and path.name.endswith((".jsonl", ".jsonl.gz"))
        }

    before = raw_hashes()
    os.remove(index_path)

    arc2 = await open_store()
    report = await arc2.rebuild()
    assert report == {"indexed": 5, "legacy": 0}
    rows = {
        (r["file_path"], r["line_number"]): r["id"]
        for r in arc2._conn.execute(
            "SELECT id, file_path, line_number FROM archive_index"
        )
    }
    assert len(rows) == 5
    for path in sorted(archive_dir.rglob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                assert record["seq"] == rows[(str(path), line_number)]
    assert {
        r["id"] for r in arc2._conn.execute("SELECT id FROM archive_index")
    } == {1, 2, 3, 4, 5}
    await arc2.close()

    after = raw_hashes()
    assert before == after, "rebuild must not rewrite raw .jsonl files"


@pytest.mark.asyncio
async def test_rebuild_legacy_lines_keep_mapped_ids(tmp_path):
    """(b) A legacy archive (lines without seq) plus an index: build the
    legacy-id-map, delete the index, rebuild, ids unchanged."""
    archive_dir = tmp_path / "archive"
    index_path = tmp_path / "archive-index.db"
    day = archive_dir / "2020" / "01" / "01.jsonl"
    day.parent.mkdir(parents=True)

    legacy_lines = [
        {
            "timestamp": 1_000_000.0,
            "event_type": "conversation",
            "agent_name": "a",
            "app_id": None,
            "project": None,
            "summary": "legacy one",
            "data": {"text": "one"},
        },
        {
            "timestamp": 1_000_001.0,
            "event_type": "conversation",
            "agent_name": "a",
            "app_id": None,
            "project": None,
            "summary": "legacy two",
            "data": {"text": "two"},
        },
        {
            "timestamp": 1_000_002.0,
            "event_type": "conversation",
            "agent_name": "a",
            "app_id": None,
            "project": None,
            "summary": "legacy three",
            "data": {"text": "three"},
        },
    ]
    day.write_text(
        "".join(json.dumps(line, default=str) + "\n" for line in legacy_lines),
        encoding="utf-8",
    )

    arc = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc.init()
    # Index the legacy lines with non-contiguous ids to prove the frozen map
    # is honoured instead of renumbering from 1.
    mapped_ids = [7, 8, 9]
    for line_number, row_id in zip(range(1, 4), mapped_ids):
        line = legacy_lines[line_number - 1]
        arc._conn.execute(
            """INSERT INTO archive_index
               (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row_id,
                line["timestamp"],
                "conversation",
                "a",
                None,
                None,
                line["summary"],
                str(day),
                line_number,
                json.dumps(line["data"], default=str),
            ),
        )
        arc._conn.execute(
            "INSERT INTO archive_fts (rowid, summary, content) VALUES (?, ?, ?)",
            (row_id, line["summary"], line["summary"]),
        )
    arc._conn.commit()
    frozen = await arc.freeze_legacy_id_map()
    assert frozen == 3
    await arc.close()

    os.remove(index_path)

    arc2 = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc2.init()
    report = await arc2.rebuild()
    assert report == {"indexed": 3, "legacy": 3}
    rows = {
        (r["file_path"], r["line_number"]): r["id"]
        for r in arc2._conn.execute(
            "SELECT id, file_path, line_number FROM archive_index"
        )
    }
    for line_number, row_id in zip(range(1, 4), mapped_ids):
        assert rows[(str(day), line_number)] == row_id
    assert {
        r["id"] for r in arc2._conn.execute("SELECT id FROM archive_index")
    } == {7, 8, 9}
    await arc2.close()


@pytest.mark.asyncio
async def test_crash_between_seq_and_raw_write_leaves_gap_never_duplicate(
    tmp_path, monkeypatch
):
    """(c) A crash after the seq is assigned but before the raw write
    consumes the id (a gap) but never reuses it.

    New behavior: the entire record() is one transaction. If the raw write
    fails, the transaction rolls back and the seq is NOT consumed.
    Subsequent records continue from the last successfully committed seq.
    """
    arc = ArchiveStore(
        archive_dir=str(tmp_path / "archive"),
        index_path=str(tmp_path / "archive-index.db"),
    )
    await arc.init()

    real_ensure_file = arc._ensure_file
    state = {"crashed": False}

    def boom(*args, **kwargs):
        if not state["crashed"]:
            state["crashed"] = True
            raise RuntimeError("crash before the raw write")
        return real_ensure_file(*args, **kwargs)

    monkeypatch.setattr(arc, "_ensure_file", boom)
    with pytest.raises(RuntimeError, match="crash before the raw write"):
        await arc.record("conversation", {"text": "lost"}, agent_name="a")

    # The seq was NOT persisted because the transaction rolled back.
    # The counter remains at 0 (no records committed yet).
    counter = arc._conn.execute(
        "SELECT value FROM archive_settings WHERE key = 'archive_seq_counter'"
    ).fetchone()
    assert counter is None or counter["value"] == "0"
    # Nothing was written to the raw files for the lost record.
    assert not list(arc._archive_dir.rglob("*.jsonl"))

    # Subsequent records start from 1 (no gap, since the failed seq was rolled back).
    ids = [
        await arc.record("conversation", {"text": f"ok {i}"}, agent_name="a")
        for i in range(3)
    ]
    assert ids == [1, 2, 3]

    seqs = []
    for path in arc._archive_dir.rglob("*.jsonl"):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    seqs.append(json.loads(line)["seq"])
    assert seqs == [1, 2, 3]
    assert len(seqs) == len(set(seqs))
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_keeps_raw_files_byte_identical(tmp_path):
    """(d) Existing .jsonl and .jsonl.gz files are byte-identical before and
    after a rebuild (hash-compare); the rebuild only reads raw files."""
    archive_dir = tmp_path / "archive"
    index_path = tmp_path / "archive-index.db"

    arc = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc.init()
    await arc.record("conversation", {"text": "plain day"}, agent_name="a")
    # A second day stored only as a .gz, as the nightly compress produces.
    gz_day = archive_dir / "2020" / "02" / "02.jsonl.gz"
    gz_day.parent.mkdir(parents=True)
    payload = (
        '{"timestamp": 2.0, "event_type": "conversation", "summary": "gz day", "data": {}}\n'
    ).encode()
    with gzip.open(gz_day, "wb") as fh:
        fh.write(payload)
    await arc.close()

    def raw_hashes():
        return {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(archive_dir.rglob("*"))
            if path.is_file() and path.name.endswith((".jsonl", ".jsonl.gz"))
        }

    before = raw_hashes()
    os.remove(index_path)

    arc2 = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc2.init()
    report = await arc2.rebuild()
    assert report["indexed"] == 2
    await arc2.close()

    after = raw_hashes()
    assert before == after, "rebuild must not rewrite raw .jsonl or .jsonl.gz files"


@pytest.mark.asyncio
async def test_rebuild_ids_unchanged_after_partial_index(tmp_path):
    """Write 5 records, drop index rows 2 and 4 only (simulating a partial
    index), rebuild: every id must be unchanged.

    Fails on origin-master: there is no rebuild at all there, and a naive
    rebuild that renumbers from 1 would also fail this assertion."""
    arc = ArchiveStore(
        archive_dir=str(tmp_path / "archive"),
        index_path=str(tmp_path / "archive-index.db"),
    )
    await arc.init()
    ids = [
        await arc.record("conversation", {"text": f"record {i}"}, agent_name="a")
        for i in range(5)
    ]
    assert ids == [1, 2, 3, 4, 5]
    arc._conn.execute("DELETE FROM archive_index WHERE id IN (2, 4)")
    arc._conn.execute("DELETE FROM archive_fts WHERE rowid IN (2, 4)")
    arc._conn.commit()
    await arc.close()

    arc2 = ArchiveStore(
        archive_dir=str(tmp_path / "archive"),
        index_path=str(tmp_path / "archive-index.db"),
    )
    await arc2.init()
    report = await arc2.rebuild()
    assert report == {"indexed": 5, "legacy": 0}
    remaining = {
        r["id"] for r in arc2._conn.execute("SELECT id FROM archive_index ORDER BY id")
    }
    assert remaining == {1, 2, 3, 4, 5}
    rows = {
        (r["file_path"], r["line_number"]): r["id"]
        for r in arc2._conn.execute(
            "SELECT id, file_path, line_number FROM archive_index"
        )
    }
    for path in sorted((tmp_path / "archive").rglob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, start=1):
                if line.strip():
                    assert rows[(str(path), line_number)] == json.loads(line)["seq"]
    await arc2.close()


@pytest.mark.asyncio
async def test_search_fts_anna_lisbon(tmp_path):
    """(a) Tokenised OR match: stopwords stripped, any term matches."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    await arc.record(event_type="conversation", data={"text": "Anna moved to Lisbon in May"}, agent_name="user")

    hits = await arc.search_fts("When did Anna move to Lisbon?")
    assert len(hits) == 1
    assert "Lisbon" in hits[0]["summary"] or "Lisbon" in hits[0]["data_json"]


@pytest.mark.asyncio
async def test_search_fts_apostrophe_does_not_raise(tmp_path):
    """(b) Punctuation in the query is tokenised, never raises FTS syntax errors."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    await arc.record(event_type="conversation", data={"text": "Caroline's group met on Tuesday"}, agent_name="user")

    hits = await arc.search_fts("Caroline's group")
    assert len(hits) == 1
    assert "Caroline" in hits[0]["summary"] or "Caroline" in hits[0]["data_json"]


@pytest.mark.asyncio
async def test_search_fts_or_matching_ranks_both_terms_first(tmp_path):
    """(c) OR semantics: single-term matches are returned, both-terms first."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    gamma = await arc.record(event_type="conversation", data={"text": "gamma"}, agent_name="user")
    both = await arc.record(event_type="conversation", data={"text": "alpha gamma alpha gamma"}, agent_name="user")
    await arc.record(event_type="conversation", data={"text": "delta"}, agent_name="user")

    hits = await arc.search_fts("alpha gamma")
    assert len(hits) == 2
    assert hits[0]["id"] == both
    assert {h["id"] for h in hits} == {both, gamma}


@pytest.mark.asyncio
async def test_search_fts_all_punctuation_returns_empty(tmp_path):
    """(d) A query with no terms returns [] instead of raising."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()
    await arc.record(event_type="conversation", data={"text": "Anna moved to Lisbon in May"}, agent_name="user")

    assert await arc.search_fts("?!'.,\"()") == []


def test_fts_match_query():
    """(e) Unit tests for the _fts_match_query helper."""
    assert _fts_match_query("When did Anna move to Lisbon?") == '"anna" OR "move" OR "lisbon"'
    assert _fts_match_query("Caroline's group") == '"caroline" OR "group"'
    assert _fts_match_query("!!!") is None
    assert _fts_match_query("a") == '"a"'
    assert _fts_match_query("and or the") == '"and" OR "or" OR "the"'
    assert _fts_match_query("anna anna lisbon") == '"anna" OR "lisbon"'
    assert _fts_match_query("Anna Lisbon") == '"anna" OR "lisbon"'


@pytest.mark.asyncio
async def test_record_fsync_enospc_invalidates_line_count(tmp_path, monkeypatch):
    """A failed fsync (ENOSPC) must invalidate the line-count cache.

    The raw line is already in the file (orphan), so the cache must be
    dropped; otherwise the next record on the same day stores a line_number
    off by one and every later provenance offset that day is wrong.
    """
    import errno

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    import stat

    import taosmd.archive as archive_mod

    fixed_ts = 1_700_000_000.0  # 2023-11-14 UTC
    monkeypatch.setattr(archive_mod.time, "time", lambda: fixed_ts)

    fsync_calls = {"n": 0}
    real_fsync = os.fsync

    def failing_fsync(fd):
        try:
            st = os.fstat(fd)
        except OSError:
            return real_fsync(fd)
        if stat.S_ISDIR(st.st_mode):
            return real_fsync(fd)  # directory fsyncs always succeed
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_fsync(fd)

    monkeypatch.setattr(archive_mod.os, "fsync", failing_fsync)

    rid1 = await arc.record(event_type="conversation", data={"text": "one"}, agent_name="a")
    assert rid1 == 1

    with pytest.raises(OSError) as exc:
        await arc.record(event_type="conversation", data={"text": "two"}, agent_name="a")
    assert exc.value.errno == errno.ENOSPC

    rid3 = await arc.record(event_type="conversation", data={"text": "three"}, agent_name="a")

    jsonl = arc._archive_dir / "2023" / "11" / "14.jsonl"
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # one + orphan two + three

    row = arc._conn.execute(
        "SELECT file_path, line_number FROM archive_index WHERE id = ?", (rid3,)
    ).fetchone()
    assert row["line_number"] == len(lines) == 3


@pytest.mark.asyncio
async def test_record_new_day_fsyncs_directory_once(tmp_path, monkeypatch):
    """The first record of a day fsyncs the new file's parent directory and its
    ancestor directories once; a second record the same day does not."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    import taosmd.archive as archive_mod

    fixed_ts = 1_700_000_000.0  # 2023-11-14 UTC
    monkeypatch.setattr(archive_mod.time, "time", lambda: fixed_ts)

    synced: list[str] = []
    real_fsync_dir_once = ArchiveStore._fsync_dir_once

    def recording_fsync_dir_once(dir_path):
        synced.append(str(dir_path))
        return real_fsync_dir_once(dir_path)

    monkeypatch.setattr(archive_mod.ArchiveStore, "_fsync_dir_once", staticmethod(recording_fsync_dir_once))

    await arc.record(event_type="conversation", data={"text": "one"}, agent_name="a")
    await arc.record(event_type="conversation", data={"text": "two"}, agent_name="a")

    if getattr(os, "O_DIRECTORY", None) is None:
        assert synced == []
    else:
        assert set(synced) == {
            str(tmp_path / "a" / "2023" / "11"),
            str(tmp_path / "a" / "2023"),
            str(tmp_path / "a"),
        }
        assert len(synced) == 3


@pytest.mark.asyncio
async def test_record_fsync_uses_archive_file_fd(tmp_path, monkeypatch):
    """The fsynced fd must be the archive file's own fd (compare st_ino)."""
    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    import taosmd.archive as archive_mod

    fixed_ts = 1_700_000_000.0  # 2023-11-14 UTC
    monkeypatch.setattr(archive_mod.time, "time", lambda: fixed_ts)

    fsynced_inos: list[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd):
        st = os.fstat(fd)
        fsynced_inos.append(st.st_ino)
        return real_fsync(fd)

    monkeypatch.setattr(archive_mod.os, "fsync", recording_fsync)

    await arc.record(event_type="conversation", data={"text": "one"}, agent_name="a")

    jsonl = arc._archive_dir / "2023" / "11" / "14.jsonl"
    assert fsynced_inos, "expected at least one fsync"
    assert jsonl.stat().st_ino in fsynced_inos, "archive file's fd was not fsynced"


@pytest.mark.asyncio
async def test_record_fsync_einval_swallowed(tmp_path, monkeypatch):
    """fsync EINVAL is logged and swallowed; the record still succeeds."""
    import errno

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    import taosmd.archive as archive_mod

    monkeypatch.setattr(archive_mod.time, "time", lambda: 1_700_000_000.0)

    def raising_fsync(fd):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(archive_mod.os, "fsync", raising_fsync)

    rid = await arc.record(event_type="conversation", data={"text": "one"}, agent_name="a")
    assert rid == 1


@pytest.mark.asyncio
async def test_record_fsync_enotsup_swallowed(tmp_path, monkeypatch):
    """fsync ENOTSUP is logged and swallowed; the record still succeeds."""
    import errno

    arc = ArchiveStore(archive_dir=str(tmp_path / "a"), index_path=str(tmp_path / "idx.db"))
    await arc.init()

    import taosmd.archive as archive_mod

    monkeypatch.setattr(archive_mod.time, "time", lambda: 1_700_000_000.0)

    enotsup = getattr(errno, "ENOTSUP", None)
    if enotsup is None:
        pytest.skip("ENOTSUP not defined on this platform")

    def raising_fsync(fd):
        raise OSError(enotsup, "Operation not supported")

    monkeypatch.setattr(archive_mod.os, "fsync", raising_fsync)

    rid = await arc.record(event_type="conversation", data={"text": "one"}, agent_name="a")
    assert rid == 1


@pytest.mark.asyncio
async def test_rebuild_refuses_rows_outside_archive_dir_and_drops_nothing(tmp_path):
    """Index rows whose raw file exists outside the archive directory make
    rebuild refuse, naming the count, and leave the index completely intact."""
    archive_dir = tmp_path / "archive"
    index_path = tmp_path / "archive-index.db"

    arc = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc.init()
    await arc.record("conversation", {"text": "inside one"}, agent_name="a")
    await arc.record("conversation", {"text": "inside two"}, agent_name="a")
    await arc.close()

    outside = tmp_path / "outside" / "stray.jsonl"
    outside.parent.mkdir(parents=True)
    outside.write_text('{"text": "stray"}\n', encoding="utf-8")
    outside_bytes = outside.read_bytes()

    arc2 = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc2.init()
    arc2._conn.execute(
        """INSERT INTO archive_index
           (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            99,
            1.0,
            "conversation",
            "stray",
            None,
            None,
            "stray",
            str(outside),
            1,
            json.dumps({"text": "stray"}, default=str),
        ),
    )
    arc2._conn.execute(
        "INSERT INTO archive_fts (rowid, summary, content) VALUES (?, ?, ?)",
        (99, "stray", "stray"),
    )
    arc2._conn.commit()

    with pytest.raises(RuntimeError, match="1 index rows point at files outside"):
        await arc2.rebuild()

    # Nothing was changed: every row is still present, raw file untouched.
    still = arc2._conn.execute("SELECT COUNT(*) FROM archive_index").fetchone()[0]
    assert still == 3
    assert {
        r["id"] for r in arc2._conn.execute("SELECT id FROM archive_index")
    } == {1, 2, 99}
    assert outside.read_bytes() == outside_bytes
    await arc2.close()


@pytest.mark.asyncio
async def test_rebuild_after_compress_old_files_still_rebuilds(tmp_path):
    """Compressed days leave .jsonl index names behind: the index name rule
    (.jsonl and .jsonl.gz are the same file) means rebuild still succeeds and
    keeps every row unchanged."""
    import os
    import time

    archive_dir = tmp_path / "archive"
    index_path = tmp_path / "archive-index.db"

    arc = ArchiveStore(archive_dir=str(archive_dir), index_path=str(index_path))
    await arc.init()
    await arc.record("conversation", {"text": "day one"}, agent_name="a")
    await arc.record("conversation", {"text": "day two"}, agent_name="a")
    before = {
        r["id"]: (r["file_path"], r["line_number"], r["summary"])
        for r in arc._conn.execute(
            "SELECT id, file_path, line_number, summary FROM archive_index"
        )
    }
    jsonl = next(archive_dir.rglob("*.jsonl"))
    os.utime(jsonl, (time.time() - 3 * 86400, time.time() - 3 * 86400))
    assert await arc.compress_old_files(days_old=1) == 1
    gz_path = jsonl.with_suffix(".jsonl.gz")
    assert not jsonl.exists() and gz_path.exists()

    report = await arc.rebuild()
    assert report == {"indexed": 2, "legacy": 0}
    after = {
        r["id"]: (r["file_path"], r["line_number"], r["summary"])
        for r in arc._conn.execute(
            "SELECT id, file_path, line_number, summary FROM archive_index"
        )
    }
    assert after == before
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_after_archive_move_still_rebuilds(tmp_path):
    """The archive directory moved; index rows re-based to the new location
    resolve inside it: rebuild succeeds and keeps every row unchanged."""
    import shutil

    old_archive = tmp_path / "archive"
    old_index = tmp_path / "archive-index.db"
    new_archive = tmp_path / "moved" / "archive"
    new_index = tmp_path / "moved" / "archive-index.db"

    arc = ArchiveStore(archive_dir=str(old_archive), index_path=str(old_index))
    await arc.init()
    await arc.record("conversation", {"text": "moved one"}, agent_name="a")
    await arc.record("conversation", {"text": "moved two"}, agent_name="a")
    before = {
        r["id"]: (r["file_path"], r["line_number"], r["summary"])
        for r in arc._conn.execute(
            "SELECT id, file_path, line_number, summary FROM archive_index"
        )
    }
    await arc.close()

    shutil.move(str(old_archive), str(new_archive))
    shutil.move(str(old_index), str(new_index))

    arc2 = ArchiveStore(archive_dir=str(new_archive), index_path=str(new_index))
    await arc2.init()
    arc2._conn.execute(
        "UPDATE archive_index SET file_path = replace(file_path, ?, ?)",
        (str(old_archive), str(new_archive)),
    )
    arc2._conn.commit()
    report = await arc2.rebuild()
    assert report == {"indexed": 2, "legacy": 0}
    after = {
        r["id"]: (r["file_path"], r["line_number"], r["summary"])
        for r in arc2._conn.execute(
            "SELECT id, file_path, line_number, summary FROM archive_index"
        )
    }
    assert set(after) == {1, 2}
    for row_id, (path, line_number, summary) in before.items():
        assert after[row_id][1:] == (line_number, summary)
        assert after[row_id][0].startswith(str(new_archive))
    await arc2.close()


def _strip_seq(archive_dir):
    """Turn every raw line into a legacy line (written before seq existed)."""
    for path in archive_dir.rglob("*.jsonl"):
        records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
        for rec in records:
            rec.pop("seq", None)
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


async def _seed(root, legacy):
    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    for text in ("one", "two", "three"):
        await arc.record("conversation", {"text": text}, agent_name="a")
    # Ids that a plain recount would not give back.
    arc._conn.execute("UPDATE archive_index SET id = id + 100")
    arc._conn.execute("UPDATE archive_fts SET rowid = rowid + 100")
    arc._conn.commit()
    await arc.close()
    if legacy:
        _strip_seq(root / "archive")
        (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    else:
        for path in (root / "archive").rglob("*.jsonl"):
            records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
            for rec in records:
                rec["seq"] += 100
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


async def _ids(arc):
    return {r["id"]: json.loads(r["data_json"])["text"]
            for r in arc._conn.execute("SELECT id, data_json FROM archive_index")}


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["seq", "legacy"])
@pytest.mark.parametrize("how", ["symlink", "copy", "copy-compressed"])
async def test_rebuild_of_a_linked_or_copied_store_keeps_every_id(tmp_path, how, legacy):
    """The index still names the first location, which still exists."""
    import gzip
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    await _seed(old, legacy)
    if how == "symlink":
        new.symlink_to(old, target_is_directory=True)
    else:
        shutil.copytree(old, new)
    if how == "copy-compressed":
        for path in (new / "archive").rglob("*.jsonl"):
            with gzip.open(str(path) + ".gz", "wb") as fh:
                fh.write(path.read_bytes())
            path.unlink()

    arc = ArchiveStore(archive_dir=str(new / "archive"), index_path=str(new / "index.db"))
    await arc.init()
    assert (await arc.rebuild())["indexed"] == 3
    assert await _ids(arc) == {101: "one", 102: "two", 103: "three"}
    for row in arc._conn.execute("SELECT file_path FROM archive_index"):
        assert row["file_path"].startswith(str(new))
    # And again, now that the index names the new location.
    await arc.rebuild()
    assert await _ids(arc) == {101: "one", 102: "two", 103: "three"}
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_refuses_when_another_record_holds_the_same_seq(tmp_path):
    """A scanned line with the same seq is not proof that the record is kept."""
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    await _seed(old, legacy=False)
    shutil.copytree(old, new)
    path = next((new / "archive").rglob("*.jsonl"))
    lines = path.read_text(encoding="utf-8").splitlines()
    other = json.loads(lines[1])
    other["data"] = {"text": "a different record"}
    lines[1] = json.dumps(other)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    arc = ArchiveStore(archive_dir=str(new / "archive"), index_path=str(new / "index.db"))
    await arc.init()
    with pytest.raises(RuntimeError, match="1 index rows point at files outside"):
        await arc.rebuild()
    assert await _ids(arc) == {101: "one", 102: "two", 103: "three"}
    assert len(await arc.search_fts("two")) == 1
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_reads_each_outside_file_once(tmp_path, monkeypatch):
    import shutil

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    await _seed(old, legacy=False)
    shutil.copytree(old, new)
    arc = ArchiveStore(archive_dir=str(new / "archive"), index_path=str(new / "index.db"))
    await arc.init()
    looked_up = []
    real = arc._archive_file_for
    monkeypatch.setattr(arc, "_archive_file_for", lambda p: looked_up.append(p) or real(p))
    arc._rows_outside(arc._iter_archive_files())
    assert len(looked_up) == 1
    await arc.close()


def _write_repeated_seq(day: Path, seq: int, summaries: list[str]) -> None:
    """Write two raw lines sharing one seq, one per summary."""
    records = [
        {
            "timestamp": 1000.0 + index,
            "event_type": "conversation",
            "agent_name": "a",
            "app_id": None,
            "project": None,
            "summary": summary,
            "data": {"text": summary},
            "seq": seq,
        }
        for index, summary in enumerate(summaries)
    ]
    day.parent.mkdir(parents=True, exist_ok=True)
    day.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _id_map(arc) -> dict[int, str]:
    return {
        row["id"]: json.loads(row["data_json"])["text"]
        for row in arc._conn.execute("SELECT id, data_json FROM archive_index")
    }


def _sidecar(root: Path) -> str:
    path = root / "archive" / ArchiveStore.LEGACY_ID_MAP
    return path.read_text(encoding="utf-8") if path.exists() else ""


async def _seed_index_pointing_at_second(root: Path, seq: int = 7) -> None:
    """Give the second of the two repeated-seq lines the seq id in the index.

    This is the shape the bug breaks: the index keeps line two under seq 7,
    so line one is the loser and its id must survive rebuilds.
    """
    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    line = root / "archive" / "2020" / "01" / "01.jsonl"
    record = json.loads(line.read_text(encoding="utf-8").splitlines()[1])
    arc._conn.execute(
        """INSERT INTO archive_index
           (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            seq,
            record["timestamp"],
            record["event_type"],
            record["agent_name"],
            record["app_id"],
            record["project"],
            record["summary"],
            str(line),
            2,
            json.dumps(record["data"], default=str),
        ),
    )
    arc._conn.commit()
    await arc.close()


async def _rebuild_ids(root: Path) -> dict[int, str]:
    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    try:
        await arc.rebuild()
        return _id_map(arc)
    finally:
        await arc.close()


@pytest.mark.asyncio
async def test_rebuild_repeated_seq_keeps_ids_stable(tmp_path):
    """Two lines sharing a seq: ids and texts identical after three rebuilds of one open store."""
    root = tmp_path
    day = root / "archive" / "2020" / "01" / "01.jsonl"
    _write_repeated_seq(day, 7, ["first", "second"])
    await _seed_index_pointing_at_second(root)
    expected = {7: "second", 8: "first"}
    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    try:
        for _ in range(3):
            await arc.rebuild()
            assert _id_map(arc) == expected
    finally:
        await arc.close()


@pytest.mark.asyncio
async def test_rebuild_repeated_seq_keeps_ids_across_reopen(tmp_path):
    """Same, closing and reopening the store between rebuilds."""
    root = tmp_path
    day = root / "archive" / "2020" / "01" / "01.jsonl"
    _write_repeated_seq(day, 7, ["first", "second"])
    await _seed_index_pointing_at_second(root)
    expected = {7: "second", 8: "first"}
    for _ in range(3):
        assert await _rebuild_ids(root) == expected


@pytest.mark.asyncio
async def test_rebuild_repeated_seq_keeps_ids_after_copytree(tmp_path):
    """The same on a store copied with shutil.copytree while the original exists."""
    root = tmp_path
    day = root / "archive" / "2020" / "01" / "01.jsonl"
    _write_repeated_seq(day, 7, ["first", "second"])
    await _seed_index_pointing_at_second(root)
    expected = {7: "second", 8: "first"}
    first = await _rebuild_ids(root)
    assert first == expected
    # Copy the whole store (raw files and index) while the original exists.
    shutil.copytree(root, tmp_path / "copy")
    for _ in range(3):
        assert await _rebuild_ids(tmp_path / "copy") == expected


@pytest.mark.asyncio
async def test_rebuild_no_repeated_seq_adds_no_legacy_map_entries(tmp_path):
    """A store with no repeated seq gains no sidecar entries on rebuild."""
    root = tmp_path
    day = root / "archive" / "2020" / "01" / "01.jsonl"
    _write_repeated_seq(day, 1, ["one", "two"])
    _write_repeated_seq(day, 2, ["three", "four"])
    # Rewrite so the two files carry distinct seqs, not a repeated pair.
    records = [
        json.loads(line) for line in day.read_text(encoding="utf-8").splitlines()
    ]
    for index, record in enumerate(records):
        record["seq"] = index + 1
    day.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    before = _sidecar(root)
    await arc.rebuild()
    after = _sidecar(root)
    assert before == after, (before, after)
    await arc.close()
