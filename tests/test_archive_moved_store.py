"""Record ids survive a restore to another path, and the loss of the index (tsk-lrrlu4)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from taosmd.archive import ArchiveStore

REL = Path("2020") / "01" / "01.jsonl"


def _record(text, seq=None, sha=False, ts=1000.0):
    record = {
        "timestamp": ts, "event_type": "conversation", "agent_name": "a", "app_id": None,
        "project": None, "summary": text, "data": {"text": text},
    }
    if seq is not None:
        record["seq"] = seq
    if sha:
        record["sha256"] = hashlib.sha256(json.dumps(record).encode()).hexdigest()
    return record


def _write(root: Path, records) -> Path:
    day = root / "archive" / REL
    day.parent.mkdir(parents=True, exist_ok=True)
    day.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return day


async def _open(root: Path) -> ArchiveStore:
    arc = ArchiveStore(archive_dir=str(root / "archive"), index_path=str(root / "index.db"))
    await arc.init()
    return arc


def _ids(arc) -> dict[str, int]:
    return {json.loads(r["data_json"])["text"]: r["id"]
            for r in arc._conn.execute("SELECT id, data_json FROM archive_index")}


async def _seed(root: Path, records, ids) -> None:
    """An index that gives line N the id ``ids[N - 1]``, as an older version left it."""
    day = _write(root, records)
    arc = await _open(root)
    for line, (record, row_id) in enumerate(zip(records, ids), start=1):
        arc._conn.execute(
            """INSERT INTO archive_index
               (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (row_id, record["timestamp"], record["event_type"], record["agent_name"], None, None,
             record["summary"], str(day), line, json.dumps(record["data"])))
    arc._conn.commit()
    await arc.close()


async def _rebuild(root: Path, times=1) -> dict[str, int]:
    arc = await _open(root)
    try:
        for _ in range(times):
            await arc.rebuild()
        return _ids(arc)
    finally:
        await arc.close()


def _move(tmp_path: Path) -> tuple[Path, Path]:
    old, new = tmp_path / "old", tmp_path / "elsewhere" / "new"
    new.parent.mkdir()
    shutil.move(str(old), str(new))
    assert not old.exists()
    return old, new


@pytest.mark.asyncio
@pytest.mark.parametrize("sha", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
async def test_moved_store_keeps_ids_of_lines_without_seq(tmp_path, sha, mapped):
    root = tmp_path / "old"
    expected = {"one": 11, "two": 12, "three": 13}
    await _seed(root, [_record(t, sha=sha) for t in expected], expected.values())
    if mapped:
        assert await _rebuild(root) == expected
    _, new = _move(tmp_path)
    raw = (new / "archive" / REL).read_bytes()
    assert await _rebuild(new, times=3) == expected
    assert await _rebuild(new) == expected, "and after a reopen"
    assert (new / "archive" / REL).read_bytes() == raw


@pytest.mark.asyncio
async def test_moved_store_with_a_repeated_seq_keeps_winner_and_loser(tmp_path):
    """The index gave seq 2 to the last line; the earlier one is the loser."""
    root = tmp_path / "old"
    records = [_record("a", 1), _record("loser", 2), _record("c", 3), _record("winner", 2)]
    expected = {"a": 1, "loser": 4, "c": 3, "winner": 2}
    await _seed(root, records, [1, 4, 3, 2])
    _, new = _move(tmp_path)
    assert await _rebuild(new, times=3) == expected


@pytest.mark.asyncio
async def test_moved_compressed_store_keeps_ids(tmp_path):
    root = tmp_path / "old"
    expected = {"one": 11, "two": 12}
    await _seed(root, [_record(t) for t in expected], expected.values())
    os.utime(root / "archive" / REL, (1000, 1000))
    arc = await _open(root)
    assert await arc.compress_old_files() == 1
    await arc.close()
    _, new = _move(tmp_path)
    assert await _rebuild(new) == expected


@pytest.mark.asyncio
async def test_lost_index_with_a_repeated_seq_does_not_swap_ids(tmp_path):
    root = tmp_path / "old"
    await _seed(root, [_record("loser", 7), _record("winner", 7)], [8, 7])
    expected = {"loser": 8, "winner": 7}
    assert await _rebuild(root) == expected
    (root / "index.db").unlink()
    assert await _rebuild(root, times=2) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("sha", [False, True])
async def test_moved_store_with_a_lost_index_keeps_ids(tmp_path, sha):
    root = tmp_path / "old"
    records = [_record("plain", sha=sha), _record("loser", 7, sha), _record("winner", 7, sha)]
    expected = {"plain": 5, "loser": 8, "winner": 7}
    await _seed(root, records, [5, 8, 7])
    assert await _rebuild(root) == expected
    _, new = _move(tmp_path)
    (new / "index.db").unlink()
    assert await _rebuild(new, times=2) == expected


def _strip_digests(root: Path) -> None:
    """The map as an older version wrote it: absolute paths, no record hash."""
    path = root / "archive" / ArchiveStore.LEGACY_ID_MAP
    entries = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("".join(
        json.dumps({k: v for k, v in e.items() if k in ("file_path", "line_number", "sha256", "id", "max_id")}) + "\n"
        for e in entries))


@pytest.mark.asyncio
async def test_old_map_with_absolute_paths_still_works(tmp_path):
    root = tmp_path / "old"
    expected = {"one": 11, "two": 12}
    await _seed(root, [_record(t, sha=True) for t in expected], expected.values())
    assert await _rebuild(root) == expected
    _strip_digests(root)
    (root / "index.db").unlink()
    assert await _rebuild(root) == expected, "same path"
    _strip_digests(root)
    _, new = _move(tmp_path)
    (new / "index.db").unlink()
    assert await _rebuild(new) == expected, "moved, by the stored line hash"


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_index", [False, True])
async def test_another_archive_at_the_same_relative_path_does_not_match(tmp_path, lost_index):
    root = tmp_path / "old"
    await _seed(root, [_record("one"), _record("two")], [11, 12])
    await _rebuild(root)
    _, new = _move(tmp_path)
    stranger = {**_record("stranger"), "summary": "one"}  # only the text in data differs
    _write(new, [stranger, _record("two")])
    if lost_index:
        (new / "index.db").unlink()
    got = await _rebuild(new)
    assert got["two"] == 12
    assert got["stranger"] > 12


@pytest.mark.asyncio
async def test_moved_store_matches_a_row_whose_index_data_was_backfilled(tmp_path):
    """Migrations add fields to data_json without touching the raw line."""
    root = tmp_path / "old"
    await _seed(root, [_record("one")], [11])
    arc = await _open(root)
    await arc.update_event_data_json(11, {"text": "one", "kind": "chat"})
    await arc.close()
    _, new = _move(tmp_path)
    assert await _rebuild(new) == {"one": 11}


@pytest.mark.asyncio
async def test_new_records_after_a_move_never_reuse_an_old_id(tmp_path):
    root = tmp_path / "old"
    await _seed(root, [_record("one"), _record("two")], [11, 12])
    _, new = _move(tmp_path)
    arc = await _open(new)
    try:
        assert await arc.record("conversation", {"text": "later"}) == 13
        await arc.rebuild()
        assert _ids(arc) == {"one": 11, "two": 12, "later": 13}
    finally:
        await arc.close()


@pytest.mark.asyncio
async def test_an_old_map_entry_never_takes_an_id_the_index_has_placed(tmp_path):
    """The index does not know line 1; a stale entry gives it 12, the id of line 2."""
    root = tmp_path / "new"
    await _seed(root, [_record("same"), _record("other")], [11, 12])
    arc = await _open(root)
    arc._conn.execute("DELETE FROM archive_index WHERE id = 11")
    arc._conn.commit()
    await arc.close()
    (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    digest = ArchiveStore._record_digest(_record("same"))
    with open(root / "archive" / ArchiveStore.LEGACY_ID_MAP, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"file_path": f"/gone/archive/{REL}", "line_number": 1, "sha256": "",
                             "digest": digest, "id": 12}) + "\n")
    got = await _rebuild(root)
    assert got["other"] == 12 and got["same"] > 12


@pytest.mark.asyncio
async def test_an_old_entry_without_any_hash_gets_a_digest_once(tmp_path):
    root = tmp_path / "old"
    await _seed(root, [_record("one")], [11])
    await _rebuild(root)
    _strip_digests(root)
    sidecar = root / "archive" / ArchiveStore.LEGACY_ID_MAP
    await _rebuild(root)
    once = sidecar.read_text()
    assert sum('"digest"' in line for line in once.splitlines()) == 1
    await _rebuild(root, times=2)
    assert sidecar.read_text() == once


def _add_entry(root: Path, line: int, row_id: int, record: dict) -> None:
    """A map entry for this line under the current path, as an older version wrote it."""
    with open(root / "archive" / ArchiveStore.LEGACY_ID_MAP, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"file_path": str(root / "archive" / REL), "line_number": line,
                             "sha256": record.get("sha256") or "", "id": row_id}) + "\n")


@pytest.mark.asyncio
async def test_the_index_row_wins_over_an_older_map_entry(tmp_path):
    root = tmp_path / "old"
    records = [_record("one", 1), _record("two", 2)]
    await _seed(root, records, [1, 2])
    _add_entry(root, 2, 12, records[1])
    assert await _rebuild(root, times=2) == {"one": 1, "two": 2}
    _, new = _move(tmp_path)
    assert await _rebuild(new) == {"one": 1, "two": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("gone", [("loser",), ("winner",), ("loser", "winner"), ("plain", "winner")])
async def test_a_partly_lost_index_keeps_ids(tmp_path, gone):
    """Lines with a row follow the row; lines without one follow the map."""
    root = tmp_path / "old"
    records = [_record("plain"), _record("loser", 7), _record("winner", 7), _record("last", 9)]
    expected = {"plain": 5, "loser": 8, "winner": 7, "last": 9}
    await _seed(root, records, expected.values())
    assert await _rebuild(root) == expected
    arc = await _open(root)
    arc._conn.executemany("DELETE FROM archive_index WHERE id = ?", [(expected[name],) for name in gone])
    arc._conn.commit()
    await arc.close()
    assert await _rebuild(root, times=2) == expected


@pytest.mark.asyncio
async def test_an_id_only_an_outdated_map_entry_holds_is_not_given_out_again(tmp_path):
    root = tmp_path / "old"
    records = [_record("one", 1), _record("two", 2), _record("new")]
    await _seed(root, records[:2], [1, 2])
    _, new = _move(tmp_path)
    _add_entry(new, 2, 12, records[1])  # under the new path: the row still names the old one
    _write(new, records)
    got = await _rebuild(new)
    assert got["two"] == 2 and got["new"] > 12
