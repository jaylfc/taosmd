"""Entries with versions (decisions, notes, to-do lines): only the newest one is found."""

import asyncio

import pytest

from taosmd import api
from tests.test_hidden_not_found_by_words import words_as_vectors  # noqa: F401 - autouse fixture

RED = "the harbour crane is painted red"
BLUE = "the harbour crane is painted blue"
GREEN = "the harbour crane is painted green"
ASK = "which colour is the harbour crane painted"
NOW = 1798554000000  # milliseconds, as a feed sends them


def entry(text, version, key="crane", path="notes/harbour.md", **metadata):
    version += NOW
    return {
        "id": f"{path}#{key}@{version}", "text": text,
        "metadata": {"kind": "decision", "source_path": path, "entry_key": key,
                     "version": version, **metadata},
    }


@pytest.fixture
def box(tmp_path):
    return Box(str(tmp_path))


class Box:
    def __init__(self, data_dir):
        self.data_dir = data_dir

    async def send(self, *items, agent="a", **kw):
        return await api.ingest_batch(list(items), agent=agent, data_dir=self.data_dir, **kw)

    async def found(self, agent="a", **kw):
        hits = await api.search(ASK, agent=agent, data_dir=self.data_dir, limit=9, **kw)
        return {h["text"] for h in hits}

    async def stores(self):
        return await api._ensure_stores(self.data_dir)

    async def archived(self):
        rows = (await self.stores())["archive"]._conn.execute(
            "SELECT COUNT(*) FROM archive_index WHERE event_type = 'conversation'")
        return rows.fetchone()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("order, wanted", [
    ([(RED, 1), (BLUE, 2)], BLUE),
    ([(RED, 1), (BLUE, 2), (RED, 1)], BLUE),  # a late repeat
    ([(BLUE, 2), (RED, 1)], BLUE),  # the older one arrives last
    ([(RED, 1), (BLUE, 2), (RED, 3)], RED),  # back to the old text
    ([(RED, 1), (BLUE, 2), (RED, 3), (BLUE, 2)], RED),
    ([(RED, 1), (GREEN, 3)], GREEN),  # version 2 was lost
])
async def test_only_the_newest_version_is_found(box, order, wanted):
    for text, version in order:
        await box.send(entry(text, version))
    assert await box.found() == {wanted}
    assert await box.archived() == len(set(order))  # every version is kept, once


@pytest.mark.asyncio
async def test_all_versions_in_one_call(box):
    await box.send(entry(BLUE, 2), entry(RED, 1), entry(GREEN, 3), entry(BLUE, 2))
    assert await box.found() == {GREEN}


@pytest.mark.asyncio
async def test_a_removed_entry_is_gone_until_a_newer_version(box):
    await box.send(entry(RED, 1))
    for _ in range(2):
        await box.send(entry(RED, 2, removed=True))
        assert await box.found() == set()
    assert await box.archived() == 2
    await box.send(entry(RED, 1))
    assert await box.found() == set()
    await box.send(entry(RED, 3))
    assert await box.found() == {RED}


@pytest.mark.asyncio
async def test_a_version_hides_only_its_own_entry(box):
    await box.send(entry(RED, 1), project="p1")
    await box.send(entry(RED, 1, key="other"), entry(RED, 1, path="notes/b.md"))
    await box.send(entry(RED, 1), agent="b")
    await box.send({"id": "plain", "text": GREEN, "metadata": {"source_path": "notes/harbour.md"}})
    await box.send(entry(BLUE, 5))
    rows = (await box.stores())["vector"]
    assert not [r for agent in "ab" for r in rows.rows_of(agent, "valid_to IS NOT NULL")]
    await box.send(entry(BLUE, 5, key="other"))
    [hidden] = rows.rows_of("a", "valid_to IS NOT NULL")
    assert hidden["text"] == RED and hidden["project"] is None
    assert await box.found(agent="b") == {RED}


@pytest.mark.asyncio
async def test_an_old_version_whose_vector_failed_stays_hidden_after_repairs(box, monkeypatch):
    from taosmd.vector_memory import VectorMemory
    real = VectorMemory.embed

    async def down(self, text, task=None, **kw):
        if RED in text:
            return []  # what a failed backend gives
        return await real(self, text, task, **kw)

    monkeypatch.setattr(VectorMemory, "embed", down)
    await box.send(entry(RED, 1), {"id": "same words", "text": RED})
    await box.send(entry(BLUE, 2))
    hits = await api.search(ASK, agent="a", data_dir=box.data_dir, limit=9)
    assert [h["text"] for h in hits].count(RED) == 1  # the plain memory, by its words
    monkeypatch.setattr(VectorMemory, "embed", real)
    for repair in (api.reconcile, api.reindex):
        await repair(agent="a", data_dir=box.data_dir)
        hits = await api.search(ASK, agent="a", data_dir=box.data_dir, limit=9)
        assert sorted({(h["text"], h["metadata"].get("source_id")) for h in hits}) == [
            (BLUE, f"notes/harbour.md#crane@{NOW + 2}"), (RED, "same words")]
        assert (await api.reconcile(agent="a", data_dir=box.data_dir, repair=False))["checked_ok"]


@pytest.mark.asyncio
async def test_a_stop_before_the_old_version_was_hidden_is_repaired_by_sending_again(box, monkeypatch):
    await box.send(entry(RED, 1))

    async def stopped(*args, **kw):
        raise RuntimeError("stopped")

    with monkeypatch.context() as m:
        m.setattr(api, "_settle_entries", stopped)
        with pytest.raises(RuntimeError):
            await box.send(entry(BLUE, 2))
    await box.send(entry(BLUE, 2))
    assert await box.found() == {BLUE}
    assert await box.archived() == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"version": None}, {"version": "7"}, {"version": 7.0}, {"version": True}, {"version": -1},
    {"version": 2**53}, {"source_path": None}, {"source_path": ""}, {"entry_key": ""},
    {"entry_key": 3}, {"removed": "yes"},
])
async def test_an_entry_with_a_wrong_field_is_refused_and_nothing_is_written(box, change):
    bad = entry(BLUE, 1)
    bad["metadata"] = {k: v for k, v in {**bad["metadata"], **change}.items() if v is not None}
    with pytest.raises(ValueError, match=next(iter(change))):
        await box.send(entry(RED, 1), bad)
    assert await box.archived() == 0


@pytest.mark.asyncio
async def test_the_id_must_name_the_version(box):
    for wrong in (None, "notes/harbour.md#crane", f"notes/harbour.md#crane@{NOW}"):
        with pytest.raises(ValueError, match="id must be"):
            await box.send({**entry(RED, 1), "id": wrong})


@pytest.mark.asyncio
async def test_items_without_an_entry_key_work_as_before(box):
    await box.send({"id": "1", "text": RED, "metadata": {"kind": "note", "version": "1.2"}})
    assert await box.found() == {RED}


@pytest.mark.asyncio
async def test_the_same_entry_in_a_second_project_is_saved_too(box):
    assert (await box.send(entry(RED, 1), project="p1"))["ingested"] == 1
    assert (await box.send(entry(BLUE, 1), project="p2"))["ingested"] == 1
    assert await box.archived() == 2
    assert await box.found(project="p1") == {RED}
    assert await box.found(project="p2") == {BLUE}
    again = await box.send(entry(BLUE, 1), project="p2")
    assert (again["ingested"], again["skipped"], await box.archived()) == (0, 1, 2)
    assert len((await box.stores())["vector"].rows_of("a", "TRUE")) == 2


@pytest.mark.asyncio
async def test_one_version_sent_twice_at_once_is_saved_once(box):
    await box.stores()  # opened first: only the sending is tested here
    # Text with a secret makes the archive wait before it writes.
    item = entry(f"{RED}, password = hunter2hunter2, key AKIAIOSFODNN7EXAMPLE", 1)
    results = await asyncio.gather(*(box.send(item) for _ in range(4)))
    assert sorted(r["ingested"] for r in results) == [0, 0, 0, 1]
    assert await box.archived() == 1
    assert len((await box.stores())["vector"].rows_of("a", "TRUE")) == 1


@pytest.mark.asyncio
async def test_reconcile_hides_what_a_cut_short_call_left_visible(box, monkeypatch):
    await box.send(entry(RED, 1))
    with monkeypatch.context() as m:
        async def cut_short(*a, **k):
            raise RuntimeError("the server stopped here")
        m.setattr(api, "_settle_entries", cut_short)
        with pytest.raises(RuntimeError):
            await box.send(entry(BLUE, 2))
    assert await box.found(mode="bm25") == {RED, BLUE}
    await api.reconcile(agent="a", data_dir=box.data_dir, repair=False)
    assert await box.found(mode="bm25") == {RED, BLUE}  # a check changes nothing
    await api.reconcile(agent="a", data_dir=box.data_dir, repair=True)
    assert await box.found(mode="bm25") == {BLUE}
