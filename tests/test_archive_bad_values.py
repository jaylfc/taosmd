"""record() refuses values the index cannot store before any write; text with
lone surrogates is stored and indexed reversibly; rebuild() tolerates one bad
existing line without stopping.

The raw JSONL files are the source of truth and are never rewritten: a line
with a lone surrogate round-trips through them byte-for-byte, while the
derived SQLite index stores an escaped copy.
"""

from __future__ import annotations

import json
import logging

import pytest

from taosmd.archive import ArchiveStore


def _store(tmp_path):
    return ArchiveStore(
        archive_dir=str(tmp_path / "archive"),
        index_path=str(tmp_path / "archive-index.db"),
    )


def _index_ids(conn):
    return [r[0] for r in conn.execute("SELECT id FROM archive_index ORDER BY id")]


def _raw_files(archive_dir):
    return sorted(
        p for p in archive_dir.rglob("*")
        if p.is_file() and p.name.endswith((".jsonl", ".jsonl.gz"))
    )


def _read_raw_records(archive_dir):
    records = []
    for path in _raw_files(archive_dir):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def _write_raw_day(archive_dir, rel, records):
    path = archive_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _base_record(seq, summary="ok", agent_name="a", extra=None):
    record = {
        "seq": seq,
        "timestamp": float(seq),
        "event_type": "conversation",
        "agent_name": agent_name,
        "app_id": None,
        "project": None,
        "summary": summary,
        "data": {"text": summary},
    }
    if extra:
        record.update(extra)
    return record


# ----------------------------------------------------------------------
# 1. record(): refuse values the index cannot store, before any write
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_record_refuses_non_string_agent_app_project(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    for field, value in (("agent_name", 2**70), ("app_id", 7), ("project", 3.5), ("agent_name", 5)):
        with pytest.raises(TypeError):
            await arc.record("conversation", {"text": "x"}, **{field: value})
    # Nothing was written: no raw line and no index row.
    assert not _raw_files(tmp_path / "archive")
    assert await arc.count() == 0
    await arc.close()


@pytest.mark.asyncio
async def test_record_summary_must_be_a_string(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    with pytest.raises(TypeError):
        await arc.record("conversation", {"text": "x"}, summary=2**70)
    assert not _raw_files(tmp_path / "archive")
    assert await arc.count() == 0
    await arc.close()


# ----------------------------------------------------------------------
# 2. Text with a lone surrogate is stored and indexed reversibly
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_record_stores_surrogate_text_reversibly(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    summary = "note \udcff with a lone surrogate"
    try:
        rid = await arc.record(
            "conversation", {"text": "data \udcff text"}, agent_name="a", summary=summary,
        )
    except UnicodeEncodeError:
        assert False, "record() raised UnicodeEncodeError for lone-surrogate text"
    assert isinstance(rid, int) and rid > 0
    # The raw line survives verbatim and round-trips through JSON.
    raw = next((tmp_path / "archive").rglob("*.jsonl")).read_text(encoding="utf-8").strip()
    record = json.loads(raw)
    assert record["summary"] == summary
    assert record["data"]["text"] == "data \udcff text"
    assert record["seq"] == rid
    # The indexed row exists and search finds it.
    rows = await arc.query(agent_name="a")
    assert len(rows) == 1
    assert rows[0]["id"] == rid
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_keeps_surrogate_line_and_every_other_row(tmp_path, caplog):
    archive_dir = tmp_path / "archive"
    records = [
        _base_record(1, "good one"),
        _base_record(2, "good two"),
        _base_record(3, "bad \udcff line"),        # lone surrogate in indexed text
        _base_record(4, "overflow agent", agent_name=2**70),  # too big for SQLite INTEGER
        _base_record(5, "good three"),
    ]
    _write_raw_day(archive_dir, "2020/01/01.jsonl", records)

    arc = _store(tmp_path)
    await arc.init()
    n_before = len(caplog.records)
    try:
        with caplog.at_level(logging.WARNING):
            report = await arc.rebuild()
    except UnicodeEncodeError:
        assert False, "rebuild() raised UnicodeEncodeError on an archive holding a lone-surrogate line"
    except OverflowError:
        assert False, "rebuild() raised an integer overflow on an archive holding an oversized agent"
    # Indexed what it could (the surrogate line is stored, escaped in the
    # index), counted the rest (the oversized agent overflows SQLite INTEGER).
    assert report["indexed"] == 4
    assert report["legacy"] == 0
    assert _index_ids(arc._conn) == [1, 2, 3, 5]
    # Exactly one warning from this rebuild, mentioning the count.
    warnings = [r.getMessage() for r in caplog.records[n_before:] if "skipped" in r.getMessage()]
    assert len(warnings) == 1 and "1" in warnings[0], warnings
    # Raw files are never rewritten and the surrogate round-trips verbatim.
    assert _read_raw_records(archive_dir) == records
    raw = _read_raw_records(archive_dir)[2]
    assert raw["summary"] == "bad \udcff line"
    # The index stores an escaped copy; id 3 is present.
    summary_in_index = arc._conn.execute(
        "SELECT summary FROM archive_index WHERE id = 3"
    ).fetchone()[0]
    assert summary_in_index == "bad \\udcff line"
    # A normal store is unchanged: new records still work and rebuild again is stable.
    rid = await arc.record("conversation", {"text": "after"}, agent_name="a")
    assert rid == 6
    report2 = await arc.rebuild()
    assert report2["indexed"] == 5
    assert _index_ids(arc._conn) == [1, 2, 3, 5, 6]
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_of_archive_holding_only_bad_lines(tmp_path, caplog):
    archive_dir = tmp_path / "archive"
    _write_raw_day(archive_dir, "2020/01/01.jsonl", [
        _base_record(1, "bad \udcff line"),
        _base_record(2, "overflow agent", agent_name=2**70),
    ])
    arc = _store(tmp_path)
    await arc.init()
    n_before = len(caplog.records)
    report = await arc.rebuild()
    assert report["indexed"] == 1
    assert report["legacy"] == 0
    assert _index_ids(arc._conn) == [1]
    warnings = [r.getMessage() for r in caplog.records[n_before:] if "skipped" in r.getMessage()]
    assert len(warnings) == 1 and "1" in warnings[0], warnings
    await arc.close()


@pytest.mark.asyncio
async def test_escaped_rows_still_match_their_raw_lines(tmp_path):
    """The index holds escaped text, the raw line the original: still one record."""
    store = _store(tmp_path)
    await store.init()
    ids = [
        await store.record("conversation", {"content": text}, summary=text, agent_name=agent)
        for agent, text in (("a", "x \ud800 y"), ("ag\ud800", "fine"), ("a", "ok"))
    ]
    expected = dict(zip(ids, (1, 2, 3)))
    store._conn.execute("UPDATE archive_index SET line_number = 4 - line_number")  # drifted rows
    rows = store._conn.execute("SELECT * FROM archive_index").fetchall()
    lines = _raw_files(tmp_path / "archive")[0].read_text(encoding="utf-8").splitlines()
    assert {i: ln for i, (ln, _) in store._place_rows(rows, lines).items()} == expected
    await store.rebuild()
    assert {r["id"]: r["line_number"] for r in store._conn.execute("SELECT * FROM archive_index")} == expected
    await store.close()
