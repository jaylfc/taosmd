"""What a search leaves out is kept in memory: it must always equal a fresh look at the rows."""

import json
import random
import sqlite3

import pytest

from taosmd import api
from taosmd.archive import ArchiveStore, _EntryRows, entry_app_id
from taosmd.vector_memory import METADATA_CHANGED, VectorMemory
from tests.test_hidden_not_found_by_words import words_as_vectors  # noqa: F401 - autouse fixture


def _fresh(path, now):
    """The rule itself, read from the rows: hidden or expired, and no visible twin."""
    conn = sqlite3.connect(path)
    gone, shown = set(), set()
    for text, valid_to in conn.execute("SELECT metadata_json, valid_to FROM vector_memory"):
        meta = json.loads(text)
        ends = meta.get("forget_after", (meta.get("metadata") or {}).get("forget_after"))
        hidden = valid_to is not None or (ends is not None and ends < now)
        (gone if hidden else shown).add(meta.get("archive_span_id"))
    conn.close()
    return gone - shown - {None}


async def _vmem(tmp_path):
    vmem = VectorMemory(str(tmp_path / "v.db"))

    async def embed(text, task=None, **kw):
        return [1.0, float(len(text) % 5)]

    vmem.embed = embed
    await vmem.init()
    return vmem


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(6))
async def test_after_any_write_by_any_connection_the_answer_is_right(tmp_path, seed):
    rnd = random.Random(seed)
    vmem = await _vmem(tmp_path)
    other = sqlite3.connect(tmp_path / "v.db")
    now = 1000.0
    for n in range(150):
        ids = [r[0] for r in vmem._conn.execute("SELECT id FROM vector_memory")]
        kind = rnd.choice(["add", "add", "add", "hide", "restore", "delete", "other", "merge", "time", "none"])
        if kind == "add":
            meta = {"agent": "a"}
            if rnd.random() < 0.9:
                meta["archive_span_id"] = rnd.randrange(40)
            if rnd.random() < 0.3:
                nested = rnd.random() < 0.5
                (meta.setdefault("metadata", {}) if nested else meta)["forget_after"] = now + rnd.randrange(-20, 60)
            await vmem.add(f"text {n}", metadata=meta)
        elif kind == "hide" and ids:
            await vmem.supersede(rnd.choice(ids))
        elif kind == "restore" and ids:
            await vmem.restore([rnd.choice(ids)])
        elif kind == "delete" and ids:
            conn = rnd.choice([vmem._conn, other])
            conn.execute("DELETE FROM vector_memory WHERE id = ?", (rnd.choice(ids),))
            conn.commit()
        elif kind == "other" and ids:
            other.execute("UPDATE vector_memory SET valid_to = ? WHERE id = ?",
                          (rnd.choice([None, 5.0]), rnd.choice(ids)))
            other.commit()
        elif kind == "merge" and ids:
            other.execute("UPDATE vector_memory SET metadata_json = ? WHERE id = ?",
                          (json.dumps({"agent": "a", "archive_span_id": rnd.randrange(40)}), rnd.choice(ids)))
            other.execute("INSERT OR REPLACE INTO store_meta VALUES (?, ?)", (METADATA_CHANGED, str(n)))
            other.commit()
        elif kind == "time":
            now += rnd.randrange(-5, 25)
        assert vmem.hidden_archive_ids(now) == _fresh(tmp_path / "v.db", now), (n, kind)
    other.close()


@pytest.mark.asyncio
async def test_a_write_that_is_taken_back_is_not_remembered(tmp_path):
    vmem = await _vmem(tmp_path)
    row_id = await vmem.add("one", metadata={"archive_span_id": 7})
    assert vmem.hidden_archive_ids() == set()
    vmem._conn.execute("BEGIN")
    vmem._conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (row_id,))
    assert vmem.hidden_archive_ids() == {7}
    vmem._conn.rollback()
    assert vmem.hidden_archive_ids() == set()


@pytest.mark.asyncio
async def test_a_merge_that_rewrites_metadata_is_noticed(tmp_path):
    from taosmd.sync_merge import merge_vectors
    dirs = [tmp_path / "x", tmp_path / "y"]
    for d in dirs:
        d.mkdir()
    ours, theirs = [await _vmem(d) for d in dirs]
    await ours.add("one", metadata={"agent": "a", "archive_span_id": 7})
    await theirs.add("one", metadata={"agent": "a", "archive_span_id": 7, "forget_after": 5})
    for vmem, at in ((ours, 1.0), (theirs, 2.0)):
        vmem._conn.execute("UPDATE vector_memory SET created_at = ?", (at,))
        vmem._conn.commit()
    assert ours.hidden_archive_ids() == set()
    merged = merge_vectors(str(dirs[0] / "v.db"), str(dirs[1] / "v.db"))
    assert merged["metadata_updated"] == 1
    assert ours.hidden_archive_ids() == {7}


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(4))
async def test_outdated_entries_after_any_write(tmp_path, seed):
    rnd = random.Random(seed)
    paths = str(tmp_path / "archive"), str(tmp_path / "i.db")
    arc, second = ArchiveStore(*paths), ArchiveStore(*paths)
    await arc.init()
    await second.init()
    for n in range(80):
        meta = {"version": rnd.randrange(9)}
        if rnd.random() < 0.2:
            meta["removed"] = True
        await rnd.choice([arc, second]).record(
            "conversation", {"content": f"t{n}", "metadata": meta}, agent_name=rnd.choice("ab"),
            app_id=entry_app_id(None, "p", str(rnd.randrange(5))) if rnd.random() < 0.8 else None,
        )
        if n == 50:
            await second.rebuild()
        fresh = _EntryRows()
        fresh.add(arc._conn, fresh.ALL)
        assert arc.outdated_entries() == fresh.out
        assert second.outdated_entries() == fresh.out
    await arc.close()
    await second.close()


@pytest.mark.asyncio
async def test_a_search_after_the_first_reads_no_metadata_again(tmp_path):
    items = [{"id": f"p#k@{v}", "text": f"crane {v}",
              "metadata": {"source_path": "p", "entry_key": "k", "version": v}} for v in range(5)]
    await api.ingest_batch(items, agent="a", data_dir=str(tmp_path))
    stores = await api._ensure_stores(str(tmp_path))
    stores["vector"].hidden_archive_ids()
    stores["archive"].outdated_entries()
    seen = []
    for name in ("vector", "archive"):
        stores[name]._conn.set_trace_callback(seen.append)
    for _ in range(3):
        stores["vector"].hidden_archive_ids()
        stores["archive"].outdated_entries()
    assert {s for s in seen} == {"PRAGMA data_version"}


@pytest.mark.asyncio
async def test_a_caller_cannot_change_what_is_kept(tmp_path):
    arc = ArchiveStore(str(tmp_path / "archive"), str(tmp_path / "i.db"))
    await arc.init()
    for kept in (arc.outdated_entries(), arc.outdated_entries("a"), arc.outdated_entries("a", "entry:x")):
        with pytest.raises(TypeError):
            kept[1] = 2
    await arc.close()


@pytest.mark.asyncio
async def test_a_row_lost_and_an_older_one_recovered_at_once_is_noticed(tmp_path):
    # An index rebuild can do both. The number of rows is then the same as before.
    arc = ArchiveStore(str(tmp_path / "archive"), str(tmp_path / "i.db"))
    await arc.init()
    for version in (1, 2, 3):
        await arc.record("conversation", {"content": f"t{version}", "metadata": {"version": version}},
                         agent_name="a", app_id=entry_app_id(None, "p", "k"))
    columns = "timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json"
    arc._conn.execute(f"CREATE TABLE lost AS SELECT id, {columns} FROM archive_index WHERE id = 1")
    arc._conn.execute("DELETE FROM archive_index WHERE id = 1")
    arc._conn.commit()
    assert arc.outdated_entries() == {2: 3}
    arc._conn.execute("DELETE FROM archive_index WHERE id = 2")
    arc._conn.execute(f"INSERT INTO archive_index (id, {columns}) SELECT id, {columns} FROM lost")
    arc._conn.commit()
    assert arc.outdated_entries() == {1: 3}
    await arc.close()


@pytest.mark.asyncio
async def test_a_new_version_never_hides_a_row_of_another_agent(tmp_path):
    def item(v):
        return {"id": f"p#k@{v}", "text": f"crane {v}",
                "metadata": {"source_path": "p", "entry_key": "k", "version": v}}

    await api.ingest_batch([item(1)], agent="a", data_dir=str(tmp_path))
    vmem = (await api._ensure_stores(str(tmp_path)))["vector"]
    span = vmem.rows_of("a", "TRUE")[0]["span"]
    # A row that names the archive entry of agent a but belongs to agent b.
    await vmem.add("a note of b", metadata={"agent": "b", "archive_span_id": span})
    await api.ingest_batch([item(2)], agent="a", data_dir=str(tmp_path))
    assert [r["hidden"] for r in vmem.rows_of("a", "TRUE")] == [True, False]
    assert [r["hidden"] for r in vmem.rows_of("b", "TRUE")] == [False]
