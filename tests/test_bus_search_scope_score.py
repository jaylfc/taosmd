"""Word search: the agent filter works before the limit, and hits carry a real score."""

import pytest

from taosmd.archive import ArchiveStore
from taosmd.api import _format_hit
from taosmd.retrieval import retrieve


async def _store(tmp_path):
    arc = ArchiveStore(str(tmp_path / "archive"), str(tmp_path / "index.db"))
    await arc.init()
    return arc


async def _post(arc, body, agent):
    return await arc.record(
        "a2a", {"from": agent, "body": body, "thread": "general"},
        agent_name=agent, app_id="general", summary=body[:200],
    )


async def _crowd(arc):
    """One message of ``mine`` behind many better matches of ``other``."""
    mine = await _post(arc, "the crane is repaired, and a long tail of words that lowers its place " * 2, "mine")
    for n in range(40):
        await _post(arc, f"crane repaired {n}", "other")
    return mine


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough", "custom"])
async def test_other_agents_messages_do_not_push_mine_out(tmp_path, strategy):
    arc = await _store(tmp_path)
    mine = await _crowd(arc)
    hits = await retrieve(
        "crane repaired", strategy=strategy, sources={"archive": arc}, limit=3, search_agents=["mine"],
    )
    assert [h["source_id"] for h in hits] == [str(mine)]
    await arc.close()


@pytest.mark.asyncio
async def test_the_store_itself_returns_only_the_asked_agents_rows(tmp_path):
    arc = await _store(tmp_path)
    mine = await _crowd(arc)
    unowned = await arc.record("conversation", {"content": "crane repaired by nobody known"}, summary="crane")
    rows = await arc.search_fts("crane repaired", limit=50, agents=["mine"])
    assert {r["id"] for r in rows} == {mine, unowned}
    assert len(await arc.search_fts("crane repaired", limit=50)) == 42
    await arc.close()


@pytest.mark.asyncio
async def test_the_project_filter_works_before_the_limit_too(tmp_path):
    arc = await _store(tmp_path)
    wanted = await arc.record(
        "conversation", {"content": "crane repaired " + "and more words " * 20}, summary="s", project="p1")
    for n in range(40):
        await arc.record("conversation", {"content": f"crane repaired {n}"}, summary="s", project="p2")
    assert [r["id"] for r in await arc.search_fts("crane repaired", limit=3, project="p1")] == [wanted]
    await arc.close()


@pytest.mark.asyncio
async def test_a_word_hit_has_a_score_that_follows_its_place(tmp_path):
    arc = await _store(tmp_path)
    for n in range(30):
        await _post(arc, f"filler line {n} about nothing", "mine")
    best = await _post(arc, "harbour crane repaired today", "mine")
    await _post(arc, "the harbour is quiet and there is nothing more to tell about it", "mine")
    hits = await retrieve(
        "harbour crane repaired", strategy="fast", sources={"archive": arc}, limit=5, search_agents=["mine"],
    )
    shown = [_format_hit(h) for h in hits]
    assert hits[0]["source_id"] == str(best)
    assert 1 >= shown[0]["confidence"] > shown[1]["confidence"] > 0
    assert shown[0]["score_kind"] == "bm25-rank"
    await arc.close()


@pytest.mark.asyncio
async def test_other_agents_messages_do_not_change_what_i_get(tmp_path):
    """Neither the rows nor their number may show in the answer."""
    arc = await _store(tmp_path)
    await _post(arc, "the crane is repaired", "mine")
    ask = dict(strategy="fast", sources={"archive": arc}, limit=5, search_agents=["mine"])
    before = [(h["source_id"], h["text"]) for h in await retrieve("crane repaired", **ask)]
    for n in range(40):
        await _post(arc, f"crane repaired {n}", "other")
    after = [(h["source_id"], h["text"]) for h in await retrieve("crane repaired", **ask)]
    assert after == before and len(after) == 1
    await arc.close()
