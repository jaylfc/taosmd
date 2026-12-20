"""Record ids survive a restore to another path, and the loss of the index (tsk-lrrlu4)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sqlite3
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


# ---------------------------------------------------------------------------
# An index row counts only for the record it was made from
# ---------------------------------------------------------------------------

DRIFT = {
    "swapped": "UPDATE archive_index SET line_number = 4 - line_number",
    "shifted": "UPDATE archive_index SET line_number = line_number + 1",
    "collided": "UPDATE archive_index SET line_number = 1",
}


def _drift(root: Path, sql: str) -> None:
    """Damage the index without opening the store, which would map the good rows first."""
    conn = sqlite3.connect(root / "index.db")
    conn.execute(sql)
    conn.commit()
    conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sql", DRIFT.values(), ids=DRIFT.keys())
@pytest.mark.parametrize("kind", ["seq", "no seq", "repeated seq"])
@pytest.mark.parametrize("moved", [False, True])
async def test_rebuild_repairs_rows_that_point_at_the_wrong_line(tmp_path, sql, kind, moved):
    root = tmp_path / "old"
    if kind == "repeated seq":
        records, ids = [_record("one", 1), _record("loser", 2), _record("winner", 2)], [1, 5, 2]
    else:
        records = [_record(t, i if kind == "seq" else None) for i, t in enumerate(("one", "two", "three"), start=1)]
        ids = [1, 2, 3] if kind == "seq" else [11, 12, 13]
    await _seed(root, records, ids)
    (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    _drift(root, sql)
    if moved:
        _, root = _move(tmp_path)
    assert await _rebuild(root, times=2) == {r["summary"]: i for r, i in zip(records, ids)}


@pytest.mark.asyncio
async def test_two_writers_on_one_day_file_then_rebuild(tmp_path):
    """Each store counts lines in memory, so the index really drifts."""
    root = tmp_path / "old"
    first, second = await _open(root), await _open(root)
    expected = {}
    for n in range(3):
        for name, arc in (("first", first), ("second", second)):
            expected[f"{name} {n}"] = await arc.record("conversation", {"text": f"{name} {n}"})
    await first.close()
    await second.close()
    arc = await _open(root)
    lines = [r[0] for r in arc._conn.execute("SELECT line_number FROM archive_index")]
    await arc.close()
    assert len(set(lines)) < len(lines), "the test needs a drifted index"
    assert await _rebuild(root, times=2) == expected


@pytest.mark.asyncio
async def test_a_drifted_row_in_a_copied_store_does_not_stop_the_rebuild(tmp_path):
    root, copy = tmp_path / "old", tmp_path / "copy"
    await _seed(root, [_record(t, i) for i, t in enumerate(("one", "two", "three"), start=1)], [1, 2, 3])
    _drift(root, DRIFT["swapped"])
    shutil.copytree(root, copy)
    assert await _rebuild(copy) == {"one": 1, "two": 2, "three": 3}


@pytest.mark.asyncio
async def test_rebuild_refuses_to_lose_an_outside_record_no_row_matches(tmp_path):
    root, other = tmp_path / "old", tmp_path / "other"
    await _seed(root, [_record("one", 1)], [1])
    _write(other, [_record("only here", 7)])
    arc = await _open(root)
    arc._conn.execute(
        """INSERT INTO archive_index (id, timestamp, event_type, summary, file_path, line_number, data_json)
           VALUES (7, 5.0, 'conversation', 'another record', ?, 1, '{}')""", (str(other / "archive" / REL),))
    (root / "archive" / REL).rename(root / "archive" / "2020" / "01" / "02.jsonl")
    with pytest.raises(RuntimeError, match="1 index rows point at files outside"):
        await arc.rebuild()
    await arc.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_digest", [False, True])
async def test_another_archive_at_the_same_path_gets_its_own_ids(tmp_path, has_digest):
    root = tmp_path / "old"
    await _seed(root, [_record("one"), _record("two")], [11, 12])
    if has_digest:
        await _rebuild(root)
    else:
        (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    _write(root, [_record("three"), _record("four", 24)])
    got = await _rebuild(root)
    assert got["four"] == 24
    assert got["three"] not in (11, 12)


@pytest.mark.asyncio
async def test_two_records_a_row_could_belong_to_decide_nothing(tmp_path):
    root = tmp_path / "old"
    same = _record("same")
    await _seed(root, [_record("other"), same, dict(same)], [11, 12, 13])
    (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    _drift(root, "UPDATE archive_index SET line_number = 1 WHERE id = 12")
    _drift(root, "DELETE FROM archive_index WHERE id = 13")
    arc = await _open(root)
    await arc.rebuild()
    ids = [r["id"] for r in arc._conn.execute("SELECT id FROM archive_index ORDER BY line_number")]
    await arc.close()
    assert ids[0] == 11 and 12 not in ids[1:]


def _row(record: dict, data: dict) -> dict:
    return {**{k: record[k] for k in ("timestamp", "event_type", "agent_name", "app_id", "project", "summary")},
            "data_json": json.dumps(data)}


@pytest.mark.parametrize("stored, raw, same", [
    ("plain", "plain", True),
    ("plain", "other", False),
    # An older version redacted ordinary words after "Bearer"; this one does not.
    ("the [REDACTED:bearer] of news", "the Bearer tidings of news", True),
    ("the [REDACTED:bearer] of news", "the Bearer tidings of war", False),
    ("a [REDACTED:bearer] b [REDACTED:bearer] c", "a Bearer x b Bearer y c", True),
    ("a [REDACTED:bearer] b [REDACTED:bearer] c", "a Bearer x Bearer y c", False),
    ("ab[REDACTED:bearer]ba", "aba", False),
    # Before redaction existed the row held the text as it was.
    ("key ghp_" + "a" * 36, "key ghp_" + "a" * 36, True),
    ("key [REDACTED:github_pat]", "key ghp_" + "a" * 36, True),
])
def test_a_row_is_compared_with_text_an_older_version_wrote(stored, raw, same):
    record = {**_record("x"), "data": {"text": raw, "nested": [{"text": raw}]}}
    row = _row(record, {"text": stored, "nested": [{"text": stored}], "acked_by": ["b"]})
    assert ArchiveStore._row_is_record(row, record) is same


@pytest.mark.asyncio
@pytest.mark.parametrize("first_seq", [None, 1])
async def test_an_outdated_entry_never_takes_an_id_a_row_gives_another_line(tmp_path, first_seq):
    root = tmp_path / "old"
    records = [_record("no row", first_seq), _record("has row")]
    await _seed(root, records, [5, 8])
    _drift(root, "DELETE FROM archive_index WHERE id = 5")
    (root / "archive" / ArchiveStore.LEGACY_ID_MAP).unlink(missing_ok=True)
    _add_entry(root, 1, 8, records[0])
    got = await _rebuild(root, times=2)
    assert got["has row"] == 8
    assert got["no row"] == first_seq if first_seq else got["no row"] > 8


async def _damaged_store(root: Path, rng: random.Random) -> tuple[Path, set[str], dict[str, int]]:
    """A store with missing, drifted and outdated evidence: (root, texts, ids the index holds)."""
    rows, row_id = [], 0
    for day in range(1, rng.randint(2, 3) + 1):
        path = root / "archive" / "2020" / "01" / f"{day:02}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        records = []
        for k in range(rng.randint(1, 5)):
            row_id += 1
            pick = rng.random()
            seq = row_id if pick < 0.5 else rng.randint(1, row_id - 1) if pick < 0.65 and row_id > 1 else None
            ts = 1000.0 + (row_id if rng.random() < 0.8 else 0)
            record = _record(f"d{day}k{k}", seq, rng.random() < 0.5, ts)
            records.append(record)
            rows.append((row_id, record, str(path), len(records)))
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    arc = await _open(root)
    held = {}
    for ident, record, path, line in rows:
        pick = rng.random()
        if pick < 0.12:
            continue  # the row is lost
        arc._conn.execute(
            """INSERT INTO archive_index
               (id, timestamp, event_type, agent_name, summary, file_path, line_number, data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (ident, record["timestamp"], record["event_type"], record["agent_name"], record["summary"],
             path, rng.randint(1, 6) if pick < 0.24 else line, json.dumps(record["data"])))
        held[record["summary"]] = ident
    arc._raise_setting_to("archive_seq_counter", row_id)  # record() always does this
    arc._conn.commit()
    await arc.close()
    if rng.random() < 0.35:  # outdated map entries
        entries = []
        for _ in range(rng.randint(1, 2)):
            _, record, path, line = rng.choice(rows)
            entries.append({"file_path": path, "line_number": line, "sha256": record.get("sha256") or "",
                            "id": rng.randint(1, row_id + 2)})
        (root / "archive" / ArchiveStore.LEGACY_ID_MAP).write_text("".join(json.dumps(e) + "\n" for e in entries))
    if rng.random() < 0.4:
        new = root.with_name(root.name + "-moved")
        shutil.move(str(root), str(new))
        root = new
    return root, {record["summary"] for _, record, _, _ in rows}, held


@pytest.mark.asyncio
async def test_rebuild_of_random_damaged_stores(tmp_path):
    """Nothing is lost or doubled, a held id stays, and a second rebuild changes nothing."""
    # The later seeds are the ones below 2,500 in which an outdated map entry
    # names an id that the index gives to another line.
    for seed in (*range(60), 644, 861, 938, 1188, 1521, 1557, 1796, 2065, 2150, 2181):
        root, texts, held = await _damaged_store(tmp_path / f"s{seed}", random.Random(seed))
        arc = await _open(root)
        await arc.rebuild()
        rows = arc._conn.execute("SELECT id, data_json FROM archive_index").fetchall()
        await arc.close()
        got = {json.loads(r["data_json"])["text"]: r["id"] for r in rows}
        assert len(rows) == len(texts) and set(got) == texts, f"seed {seed}: a record was lost or doubled"
        assert {t: got[t] for t in held} == held, f"seed {seed}: an id the index holds moved"
        assert await _rebuild(root) == got, f"seed {seed}: the second rebuild changed ids"
