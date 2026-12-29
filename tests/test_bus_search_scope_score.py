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
    # Three of the three words asked for, and one of them.
    assert [h["confidence"] for h in shown] == pytest.approx([1.0, 1 / 3], abs=1e-3)
    assert shown[0]["score_kind"] == "bm25-rank"
    await arc.close()


@pytest.mark.asyncio
async def test_other_agents_messages_do_not_change_what_i_get(tmp_path):
    """Neither the rows nor their number may show in the answer."""
    arc = await _store(tmp_path)
    await _post(arc, "the crane is repaired", "mine")
    ask = dict(strategy="fast", sources={"archive": arc}, limit=5, search_agents=["mine"])
    before = [(h["source_id"], h["text"], _format_hit(h)["confidence"]) for h in await retrieve("crane repaired", **ask)]
    for n in range(40):
        await _post(arc, f"crane repaired {n}", "other")
    after = [(h["source_id"], h["text"], _format_hit(h)["confidence"]) for h in await retrieve("crane repaired", **ask)]
    assert after == before and len(after) == 1
    await arc.close()


@pytest.mark.asyncio
async def test_with_a_damaged_word_index_the_scope_and_the_score_still_hold(tmp_path):
    arc = await _store(tmp_path)
    mine = await _post(arc, "the harbour crane is repaired", "mine")
    await _post(arc, "the harbour crane is repaired too", "other")
    arc._conn.execute("DROP TABLE archive_fts")
    hits = await retrieve(
        "harbour crane", strategy="fast", sources={"archive": arc}, limit=5, search_agents=["mine"],
    )
    [shown] = [_format_hit(h) for h in hits]
    assert hits[0]["source_id"] == str(mine)
    assert (shown["confidence"], shown["score_kind"]) == (1.0, "bm25-rank")
    await arc.close()


@pytest.mark.asyncio
async def test_with_a_damaged_word_index_a_part_of_a_word_is_no_word(tmp_path):
    arc = await _store(tmp_path)
    whole = await _post(arc, "the cat sleeps", "mine")
    part = await _post(arc, "concatenate the lines", "mine")
    arc._conn.execute("DROP TABLE archive_fts")
    assert {r["id"]: r["score"] for r in await arc.search_fts("cat")} == {whole: 1.0, part: 0.0}
    await arc.close()


@pytest.mark.asyncio
async def test_matches_are_kept_when_the_score_cannot_be_worked_out(tmp_path, monkeypatch):
    arc = await _store(tmp_path)
    wanted = await _post(arc, "the harbour is quiet", "mine")

    def broken(self, match, rows):
        raise RuntimeError("no score")

    monkeypatch.setattr(type(arc), "_add_word_scores", broken)
    assert [r["id"] for r in await arc.search_fts("quiet absent")] == [wanted]
    await arc.close()


@pytest.mark.asyncio
async def test_a_store_that_takes_agents_by_position_only_still_answers():
    class Own:
        async def search_fts(self, query, agents=None, /, limit=20):
            return [{"id": 1, "summary": "crane", "data_json": "{}", "timestamp": 1.0, "agent_name": "mine"}]

    hits = await retrieve("crane", strategy="fast", sources={"archive": Own()}, limit=5, search_agents=["mine"])
    assert len(hits) == 1
