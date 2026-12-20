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


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", [None, 5, ["conversation"]], ids=str)
async def test_record_refuses_an_event_type_that_is_not_text(tmp_path, event_type):
    arc = _store(tmp_path)
    await arc.init()
    with pytest.raises(TypeError, match="event_type must be a string, got"):
        await arc.record(event_type, {"text": "x"})
    assert not _raw_files(tmp_path / "archive")
    await arc.close()


@pytest.mark.asyncio
async def test_a_surrogate_in_the_event_type_is_stored_and_survives_a_rebuild(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    rid = await arc.record("kind \ud800", {"text": "hi"}, agent_name="a")
    await arc.rebuild()
    row = arc._conn.execute("SELECT id, event_type FROM archive_index").fetchone()
    assert tuple(row) == (rid, "kind \\ud800")
    assert _read_raw_records(tmp_path / "archive")[0]["event_type"] == "kind \ud800"
    await arc.close()


def _line(seq, text, **changes):
    return json.dumps({**_base_record(seq or 2, text), "seq": seq, **changes})


BAD_LINES = {
    "agent is a list": _line(2, "bad", agent_name=["x"]),
    "agent is an object": _line(2, "bad", agent_name={"a": 1}),
    "agent is a huge integer": _line(2, "bad", agent_name=2**70),
    "type is a list": _line(2, "bad", event_type=["x"]),
    "summary is a list": _line(2, "bad", summary=["x"]),
    "time is a list": _line(2, "bad", timestamp=[1]),
    "time is a huge integer": _line(2, "bad", timestamp=10**400),
    "time is NaN": _line(2, "bad", timestamp=float("nan")),
    "a number with 5,000 digits": '{"seq": 2, "data": {"n": ' + "9" * 5000 + "}}",
    "nested 100,000 deep": '{"seq": 2, "data": ' + "[" * 100_000 + "]" * 100_000 + "}",
}
ODD_LINES = {
    "summary is a number": _line(2, "bad", summary=5),
    "agent is a small integer": _line(2, "bad", agent_name=5),
    "agent is a fraction": _line(2, "bad", agent_name=5.5),
    "agent is true": _line(2, "bad", agent_name=True),
    "time is text": _line(2, "bad", timestamp="abc"),
    "data is a list": _line(2, "bad", data=[1]),
    "hash is a list": _line(None, "bad", sha256=["x"]),
    "seq is past what SQLite holds": _line(2**70, "bad"),
    "seq leaves no room for another": _line(2**63 - 1, "bad"),
    "nested 400 deep": '{"seq": 2, "data": {"x": ' + "[" * 400 + "]" * 400 + "}}",
}


async def _rebuild_around(tmp_path, line):
    day = tmp_path / "archive" / "2020" / "01" / "01.jsonl"
    day.parent.mkdir(parents=True)
    raw = "\n".join([_line(1, "first"), line, _line(3, "last")]) + "\n"
    day.write_text(raw, encoding="utf-8")
    arc = _store(tmp_path)
    await arc.init()
    report = await arc.rebuild()
    again = await arc.rebuild()
    assert again == report
    assert day.read_text(encoding="utf-8") == raw
    ids = {r["summary"]: r["id"] for r in arc._conn.execute("SELECT * FROM archive_index")}
    assert ids["first"] == 1 and ids["last"] == 3
    assert len(await arc.search_fts("last")) == 1
    assert await arc.record("conversation", {"text": "later"}) < 100, "ids go on as before"
    await arc.close()
    return report


@pytest.mark.asyncio
@pytest.mark.parametrize("line", BAD_LINES.values(), ids=BAD_LINES.keys())
async def test_a_line_that_cannot_be_indexed_is_skipped(tmp_path, line):
    assert (await _rebuild_around(tmp_path, line))["indexed"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ODD_LINES.values(), ids=ODD_LINES.keys())
async def test_an_odd_line_is_indexed(tmp_path, line):
    assert (await _rebuild_around(tmp_path, line))["indexed"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["agent_name", "app_id", "project"])
async def test_a_number_in_a_text_column_still_matches_its_line(tmp_path, field):
    """Older versions took numbers; SQLite stored them as text."""
    day = tmp_path / "archive" / "2020" / "01" / "01.jsonl"
    day.parent.mkdir(parents=True)
    record = json.loads(_line(None, "old", **{field: 5}))
    day.write_text(json.dumps(record) + "\n", encoding="utf-8")
    arc = _store(tmp_path)
    await arc.init()
    arc._conn.execute(
        """INSERT INTO archive_index
           (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
           VALUES (12, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
        (record["timestamp"], record["event_type"], record.get("agent_name"), record.get("app_id"),
         record.get("project"), record["summary"], str(day), json.dumps(record["data"])))
    await arc.rebuild()
    assert _index_ids(arc._conn) == [12]
    await arc.close()


@pytest.mark.asyncio
async def test_a_skipped_outside_record_does_not_count_as_saved(tmp_path, monkeypatch):
    """Rebuild refuses when the copy of an outside record cannot be indexed."""
    import shutil

    from taosmd import archive as archive_module

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    arc = _store(old)
    await arc.init()
    await arc.record("conversation", {"text": "kept"}, agent_name="a", summary="kept")
    await arc.record("conversation", {"text": "lost"}, agent_name="a", summary="lost")
    await arc.close()
    shutil.copytree(old, new)
    arc = _store(new)
    await arc.init()
    real = archive_module._redact_leaves

    def too_deep(value):
        if value == {"text": "lost"}:
            raise RecursionError
        return real(value)

    monkeypatch.setattr(archive_module, "_redact_leaves", too_deep)
    with pytest.raises(RuntimeError, match="1 index rows point at files outside"):
        await arc.rebuild()
    assert len(_index_ids(arc._conn)) == 2
    await arc.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [990, 3000])
async def test_a_row_for_a_line_nested_too_deep_does_not_stop_open_or_rebuild(tmp_path, depth):
    """Older versions did not walk the data, so they could index such a record."""
    day = tmp_path / "archive" / "2020" / "01" / "01.jsonl"
    day.parent.mkdir(parents=True)
    deep = "[" * depth + "]" * depth
    line = _line(None, "deep", data="DEEP").replace('"DEEP"', '{"x": ' + deep + "}")
    day.write_text(_line(1, "first") + "\n" + line + "\n", encoding="utf-8")
    arc = _store(tmp_path)
    await arc.init()
    arc._conn.execute(
        """INSERT INTO archive_index
           (id, timestamp, event_type, agent_name, summary, file_path, line_number, data_json)
           VALUES (9, 2.0, 'conversation', 'a', 'deep', ?, 2, ?)""",
        (str(day), '{"x": ' + deep.replace("[]", '["changed"]') + "}"))
    arc._conn.commit()
    await arc.close()
    arc = _store(tmp_path)
    await arc.init()
    assert (await arc.rebuild())["indexed"] == 1
    assert _index_ids(arc._conn) == [1]
    await arc.close()


@pytest.mark.asyncio
async def test_two_halves_of_one_emoji_are_indexed_the_same_by_record_and_rebuild(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    text = "pair \ud83d\ude00 lone \ud83d end"
    await arc.record("conversation", {"text": text}, summary=text, agent_name=text, app_id=text, project=text)

    def index():
        return (
            [tuple(r) for r in arc._conn.execute("SELECT * FROM archive_index")],
            [tuple(r) for r in arc._conn.execute("SELECT summary, content FROM archive_fts")],
        )

    before = index()
    assert arc._conn.execute("SELECT summary FROM archive_index").fetchone()[0] == "pair \U0001f600 lone \\ud83d end"
    await arc.rebuild()
    assert index() == before
    await arc.close()
