"""Search over agent bus messages: the whole message is searchable, old rows too."""

import json
import sqlite3

import pytest

from taosmd.archive import ArchiveStore
from taosmd.retrieval import _adapt_archive

LONG = "@reader Status of the harbour work. " + "Nothing else to say here. " * 12 + "The crane code word is zanzibar."


def _store(tmp_path):
    return ArchiveStore(str(tmp_path / "archive"), str(tmp_path / "index.db"))


async def _post(arc, body, agent="writer", **extra):
    return await arc.record(
        "a2a", {"from": agent, "body": body, "thread": "general", **extra},
        agent_name=agent, app_id="general", summary=body[:200],
    )


def _as_old_code_left_it(tmp_path):
    """Put the text index back to what older versions wrote: the summary only."""
    conn = sqlite3.connect(tmp_path / "index.db")
    conn.execute("UPDATE archive_fts SET content = summary")
    conn.execute("DELETE FROM archive_settings WHERE key = 'fts_bus_body_upto'")
    conn.commit()
    conn.close()


@pytest.mark.asyncio
async def test_a_word_past_the_summary_is_found(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    assert LONG.index("zanzibar") > 200
    row_id = await _post(arc, LONG)
    assert [r["id"] for r in await arc.search_fts("zanzibar")] == [row_id]
    await arc.close()


@pytest.mark.asyncio
async def test_old_messages_become_searchable_on_open_and_nothing_else_changes(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    row_id = await _post(arc, LONG)
    note = await arc.record("conversation", {"role": "user", "content": "a plain note"}, summary="a plain note")
    await arc.close()
    _as_old_code_left_it(tmp_path)

    def rows():
        conn = sqlite3.connect(tmp_path / "index.db")
        try:
            return conn.execute("SELECT * FROM archive_index ORDER BY id").fetchall()
        finally:
            conn.close()

    before = rows()
    arc = _store(tmp_path)
    await arc.init()
    assert [r["id"] for r in await arc.search_fts("zanzibar")] == [row_id]
    assert [r["id"] for r in await arc.search_fts("plain")] == [note]
    await arc.close()
    assert rows() == before


@pytest.mark.asyncio
async def test_messages_written_by_an_older_version_in_between_are_added_too(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    await _post(arc, "first message")
    await arc.close()
    arc = _store(tmp_path)
    await arc.init()
    late = await _post(arc, LONG)
    await arc.close()
    conn = sqlite3.connect(tmp_path / "index.db")
    conn.execute("UPDATE archive_fts SET content = summary WHERE rowid = ?", (late,))
    conn.commit()
    conn.close()
    arc = _store(tmp_path)
    await arc.init()
    assert [r["id"] for r in await arc.search_fts("zanzibar")] == [late]
    await arc.close()


@pytest.mark.asyncio
async def test_the_catch_up_goes_on_where_it_stopped(tmp_path, monkeypatch):
    arc = _store(tmp_path)
    await arc.init()
    ids = [await _post(arc, f"{LONG} number{n}") for n in range(5)]
    await arc.close()
    _as_old_code_left_it(tmp_path)
    monkeypatch.setattr(ArchiveStore, "FTS_BODY_STEP", 2)
    real, seen = ArchiveStore._raise_setting_to, []

    def stop_in_step_two(self, key, value):
        if key == self.FTS_BODY_KEY:
            seen.append(value)
            if len(seen) == 2:
                raise sqlite3.OperationalError("disk full")
        real(self, key, value)

    monkeypatch.setattr(ArchiveStore, "_raise_setting_to", stop_in_step_two)
    arc = _store(tmp_path)
    await arc.init()  # the store opens, the first step is kept, the second is undone
    assert sorted(r["id"] for r in await arc.search_fts("zanzibar")) == ids[:2]
    await arc.close()
    arc = _store(tmp_path)
    await arc.init()
    assert sorted(r["id"] for r in await arc.search_fts("zanzibar")) == ids
    await arc.close()


@pytest.mark.asyncio
async def test_a_damaged_row_does_not_stop_the_store_from_opening(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    bad = await _post(arc, "damaged one")
    good = await _post(arc, LONG)
    await arc.close()
    _as_old_code_left_it(tmp_path)
    conn = sqlite3.connect(tmp_path / "index.db")
    conn.execute("UPDATE archive_index SET data_json = '{broken' WHERE id = ?", (bad,))
    conn.commit()
    conn.close()
    arc = _store(tmp_path)
    await arc.init()
    assert [r["id"] for r in await arc.search_fts("zanzibar")] == [good]
    assert [r["id"] for r in await arc.search_fts("damaged")] == [bad]
    await arc.close()


@pytest.mark.asyncio
async def test_rebuild_keeps_the_whole_message_searchable(tmp_path):
    arc = _store(tmp_path)
    await arc.init()
    row_id = await _post(arc, LONG)
    await arc.rebuild()
    assert [r["id"] for r in await arc.search_fts("zanzibar")] == [row_id]
    await arc.close()


def test_a_hit_shows_the_message_and_not_only_its_first_200_characters():
    row = {"id": 1, "summary": LONG[:200], "event_type": "a2a", "data_json": json.dumps({"from": "writer", "body": LONG})}
    assert _adapt_archive([row])[0]["text"] == LONG
