"""One unreadable legacy path must not stop the legacy id map pass.

The unreadable path is simulated by making Path.exists raise PermissionError
for one file, so the tests do not depend on file modes (they may run as root).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from taosmd.archive import ArchiveStore
from tests.test_archive_stable_ids import (
    _index_ids,
    _insert_old_row,
    _raw_hashes,
    _store,
    _write_legacy_day,
)

DAYS = ["2020/01/01.jsonl", "2020/01/02.jsonl", "2020/01/03.jsonl"]


class Denied:
    """Context for making one raw path unreadable through Path.exists."""

    def __init__(self, monkeypatch):
        self.mp = monkeypatch
        self.target: str | None = None
        self.real = Path.exists

        def exists(path, *a, **k):
            if self.target and str(path).startswith(self.target):
                raise PermissionError(13, "denied")
            return self.real(path, *a, **k)

        monkeypatch.setattr(Path, "exists", exists)

    def on(self, path: Path) -> None:
        self.target = str(path)

    def off(self) -> None:
        self.target = None


async def _legacy_store(tmp_path: Path):
    """Three legacy day files with one index row each (ids 1, 2, 3), closed."""
    archive_dir = tmp_path / "archive"
    paths = [_write_legacy_day(archive_dir, rel, [i]) for i, rel in enumerate(DAYS, 1)]
    arc = _store(tmp_path)
    await arc.init()
    for i, p in enumerate(paths, 1):
        _insert_old_row(arc._conn, i, p, 1)
    await arc.close()
    # the rows went in after the first open, so the map has not seen them yet
    return paths


def _map_entries(tmp_path: Path) -> list[dict]:
    m = tmp_path / "archive" / "legacy-id-map"
    if not m.is_file():
        return []
    out = []
    for line in m.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return [e for e in out if "id" in e]


def _mapped_ids(tmp_path: Path) -> set[int]:
    return {e["id"] for e in _map_entries(tmp_path)}


def _setting(tmp_path: Path, key: str):
    c = sqlite3.connect(tmp_path / "archive-index.db")
    try:
        row = c.execute("SELECT value FROM archive_settings WHERE key = ?", (key,)).fetchone()
    finally:
        c.close()
    return row[0] if row else None


@pytest.mark.asyncio
async def test_one_unreadable_path_of_three_still_maps_the_other_two(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    denied = Denied(monkeypatch)
    denied.on(paths[1])
    a = _store(tmp_path)
    await a.init()
    await a.close()
    assert _mapped_ids(tmp_path) == {1, 3}
    assert all(e["sha256"] for e in _map_entries(tmp_path))


@pytest.mark.asyncio
async def test_failure_then_record_then_clear_maps_every_row_with_its_id(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    denied = Denied(monkeypatch)
    denied.on(paths[1])
    a = _store(tmp_path)
    await a.init()
    await a.record("conversation", {"text": "new"}, summary="new")
    await a.close()
    # the watermark must not have passed the unmapped row (id 2)
    assert int(_setting(tmp_path, "legacy_id_map_watermark")) < 2

    denied.off()
    b = _store(tmp_path)
    await b.init()
    await b.close()
    by_id = {e["id"]: e["file_path"] for e in _map_entries(tmp_path)}
    assert set(by_id) == {1, 2, 3}
    assert by_id[2].endswith("02.jsonl")
    # fully mapped again: a later record may move the watermark to the top
    c = _store(tmp_path)
    await c.init()
    top = await c.record("conversation", {"text": "later"}, summary="later")
    await c.close()
    assert int(_setting(tmp_path, "legacy_id_map_watermark")) == top


@pytest.mark.asyncio
async def test_store_already_in_the_broken_state_repairs_on_open(tmp_path):
    await _legacy_store(tmp_path)
    # what the old code left behind: watermark at the top, no map at all
    c = sqlite3.connect(tmp_path / "archive-index.db")
    c.execute(
        "INSERT OR REPLACE INTO archive_settings (key, value) VALUES ('legacy_id_map_watermark', '9')"
    )
    c.execute("DELETE FROM archive_settings WHERE key LIKE 'legacy_id_map_%' AND key != 'legacy_id_map_watermark'")
    c.commit()
    c.close()
    assert not (tmp_path / "archive" / "legacy-id-map").exists()

    a = _store(tmp_path)
    await a.init()
    await a.close()
    assert _mapped_ids(tmp_path) == {1, 2, 3}


@pytest.mark.asyncio
async def test_broken_state_with_still_unreadable_file_repairs_once_readable(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    c = sqlite3.connect(tmp_path / "archive-index.db")
    c.execute(
        "INSERT OR REPLACE INTO archive_settings (key, value) VALUES ('legacy_id_map_watermark', '9')"
    )
    c.execute("DELETE FROM archive_settings WHERE key LIKE 'legacy_id_map_%' AND key != 'legacy_id_map_watermark'")
    c.commit()
    c.close()
    denied = Denied(monkeypatch)
    denied.on(paths[0])
    a = _store(tmp_path)
    await a.init()
    await a.close()
    assert _mapped_ids(tmp_path) == {2, 3}
    denied.off()
    b = _store(tmp_path)
    await b.init()
    await b.close()
    assert _mapped_ids(tmp_path) == {1, 2, 3}


@pytest.mark.asyncio
async def test_rebuild_refuses_with_an_unreadable_path_and_drops_nothing(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    denied = Denied(monkeypatch)
    denied.on(paths[1])
    a = _store(tmp_path)
    await a.init()
    before = _raw_hashes(tmp_path / "archive")
    fts_before = a._conn.execute("SELECT COUNT(*) FROM archive_fts").fetchone()[0]
    with pytest.raises(RuntimeError, match="1 "):
        await a.rebuild()
    assert _index_ids(a._conn) == [1, 2, 3]
    assert a._conn.execute("SELECT COUNT(*) FROM archive_fts").fetchone()[0] == fts_before

    denied.off()
    result = await a.rebuild()
    assert result["indexed"] == 3
    assert _index_ids(a._conn) == [1, 2, 3]
    rows = {
        r["id"]: r["file_path"]
        for r in a._conn.execute("SELECT id, file_path FROM archive_index")
    }
    assert rows[2].endswith("02.jsonl")
    assert _raw_hashes(tmp_path / "archive") == before
    await a.close()


@pytest.mark.asyncio
async def test_missing_file_gets_no_empty_sha_entry(tmp_path):
    paths = await _legacy_store(tmp_path)
    paths[1].unlink()
    a = _store(tmp_path)
    await a.init()
    await a.close()
    entries = _map_entries(tmp_path)
    assert {e["id"] for e in entries} == {1, 3}
    assert all(e["sha256"] for e in entries)


@pytest.mark.asyncio
async def test_read_failure_gets_no_empty_sha_entry(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    real = ArchiveStore._read_archive_lines

    def flaky(self, path):
        if str(path) == str(paths[1]):
            raise OSError(5, "io error")
        return real(self, path)

    monkeypatch.setattr(ArchiveStore, "_read_archive_lines", flaky)
    a = _store(tmp_path)
    await a.init()
    await a.close()
    entries = _map_entries(tmp_path)
    assert {e["id"] for e in entries} == {1, 3}
    assert all(e["sha256"] for e in entries)
    monkeypatch.setattr(ArchiveStore, "_read_archive_lines", real)
    b = _store(tmp_path)
    await b.init()
    await b.close()
    assert _mapped_ids(tmp_path) == {1, 2, 3}


@pytest.mark.asyncio
async def test_healthy_reopen_stays_free_after_the_first_audit(tmp_path, monkeypatch):
    await _legacy_store(tmp_path)
    a = _store(tmp_path)
    await a.init()
    await a.close()
    reads = []
    real = ArchiveStore._read_archive_lines

    def counting(self, path):
        reads.append(str(path))
        return real(self, path)

    monkeypatch.setattr(ArchiveStore, "_read_archive_lines", counting)
    for _ in range(3):
        b = _store(tmp_path)
        await b.init()
        await b.close()
    assert reads == []


@pytest.mark.asyncio
async def test_repeated_opens_with_a_pending_row_do_not_regrow_the_map(tmp_path, monkeypatch):
    paths = await _legacy_store(tmp_path)
    denied = Denied(monkeypatch)
    denied.on(paths[1])
    for _ in range(3):
        a = _store(tmp_path)
        await a.init()
        await a.close()
    entries = _map_entries(tmp_path)
    assert sorted(e["id"] for e in entries) == [1, 3]


def test_unopenable_gz_counts_as_unreadable_and_rebuild_refuses(tmp_path, monkeypatch):
    """A .gz that stats but cannot be opened is unreadable, not damaged."""
    import asyncio
    import gzip

    from taosmd.archive import ArchiveStore

    async def go():
        store = ArchiveStore(tmp_path / "archive", str(tmp_path / "i.db"))
        await store.init()
        for i in range(3):
            await store.record("conversation", {"content": f"m{i}"}, summary=f"m{i}")
        await store.close()
        raw = next((tmp_path / "archive").rglob("*.jsonl"))
        gz = raw.parent / (raw.name + ".gz")
        gz.write_bytes(gzip.compress(raw.read_bytes()))
        raw.unlink()

        real_open = gzip.open

        def deny(path, *args, **kwargs):
            if str(path) == str(gz):
                raise PermissionError(13, "denied")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(gzip, "open", deny)
        store = ArchiveStore(tmp_path / "archive", str(tmp_path / "i.db"))
        await store.init()
        try:
            with pytest.raises((RuntimeError, OSError)):
                await store.rebuild()
            count = store._conn.execute("SELECT COUNT(*) FROM archive_index").fetchone()[0]
            assert count == 3
            monkeypatch.setattr(gzip, "open", real_open)
            assert (await store.rebuild())["indexed"] == 3
        finally:
            await store.close()

    asyncio.run(go())


def _seqless_store(tmp_path, n=3):
    """A closed store with n records whose raw lines carry no seq and no map."""
    import asyncio
    import json
    import sqlite3

    from taosmd.archive import ArchiveStore

    async def build():
        store = ArchiveStore(tmp_path / "archive", str(tmp_path / "i.db"))
        await store.init()
        for i in range(n):
            await store.record("conversation", {"content": f"m{i}"}, summary=f"m{i}")
        await store.close()

    asyncio.run(build())
    raw = next((tmp_path / "archive").rglob("*.jsonl"))
    lines = [json.loads(x) for x in raw.read_text().splitlines()]
    for rec in lines:
        rec.pop("seq", None)
    raw.write_text("".join(json.dumps(r) + "\n" for r in lines))
    for side in (tmp_path / "archive").rglob("legacy-id-map"):
        side.unlink()
    conn = sqlite3.connect(tmp_path / "i.db")
    conn.execute("DELETE FROM archive_settings WHERE key LIKE 'legacy%'")
    conn.commit()
    conn.close()
    return raw


def test_invalid_utf8_plain_file_does_not_stop_the_store_opening(tmp_path):
    import asyncio

    from taosmd.archive import ArchiveStore

    raw = _seqless_store(tmp_path)
    raw.write_bytes(raw.read_bytes() + b"\xff\xfe broken\n")

    async def go():
        store = ArchiveStore(tmp_path / "archive", str(tmp_path / "i.db"))
        await store.init()
        try:
            assert store._read_int_setting(store.LEGACY_MAP_PENDING_KEY) == 1
            with pytest.raises(RuntimeError):
                await store.rebuild()
            assert store._conn.execute("SELECT COUNT(*) FROM archive_index").fetchone()[0] == 3
        finally:
            await store.close()

    asyncio.run(go())


def test_stale_second_opener_does_not_clear_a_pending_row(tmp_path, monkeypatch):
    """Another process marked row 1 pending after this one read its watermark."""
    import asyncio
    import sqlite3

    from taosmd.archive import ArchiveStore

    _seqless_store(tmp_path)
    conn = sqlite3.connect(tmp_path / "i.db")
    conn.execute("INSERT INTO archive_settings (key, value) VALUES ('legacy_id_map_watermark', '3')")
    conn.execute("INSERT INTO archive_settings (key, value) VALUES ('legacy_id_map_audited', '1')")
    conn.commit()
    conn.close()

    real = ArchiveStore._load_legacy_map_watermark

    def load_then_race(self):
        real(self)
        other = sqlite3.connect(tmp_path / "i.db")
        other.execute("UPDATE archive_settings SET value = '0' WHERE key = 'legacy_id_map_watermark'")
        other.execute("INSERT INTO archive_settings (key, value) VALUES ('legacy_id_map_pending', '1')")
        other.commit()
        other.close()

    monkeypatch.setattr(ArchiveStore, "_load_legacy_map_watermark", load_then_race)

    async def go():
        store = ArchiveStore(tmp_path / "archive", str(tmp_path / "i.db"))
        await store.init()
        try:
            assert store._read_int_setting(store.LEGACY_MAP_PENDING_KEY) == 1
            await store.record("conversation", {"content": "new"}, summary="new")
            assert store._read_int_setting(store.LEGACY_MAP_WATERMARK_KEY) == 0
        finally:
            await store.close()

    asyncio.run(go())
