"""A hidden or expired memory is not found by its words in the archive either."""

import hashlib
import time

import pytest

from taosmd import answer_context, api
from taosmd.retrieval import retrieve
from taosmd.vector_memory import VectorMemory

RED = "the harbour crane is painted red"
BLUE = "the harbour crane is painted blue"
ASK = "which colour is the harbour crane painted"


@pytest.fixture(autouse=True)
def words_as_vectors(monkeypatch):
    async def embed(self, text, task=None, **kw):
        out = [0.0] * 64
        for word in text.lower().split():
            out[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return out

    monkeypatch.setattr(VectorMemory, "embed", embed)


async def _found(data_dir, agent="a", **kw):
    hits = await api.search(ASK, agent=agent, data_dir=str(data_dir), limit=5, **kw)
    return {(h["text"], h["source"]) for h in hits}


async def _hide(data_dir, text, agent="a"):
    vmem = (await api._ensure_stores(str(data_dir)))["vector"]
    [row] = [r for r in vmem.rows_of(agent, "valid_to IS NULL") if r["text"] == text]
    assert await vmem.supersede(row["id"], agent=agent)
    return row["id"]


@pytest.mark.asyncio
async def test_a_hidden_memory_is_gone_from_every_kind_of_search(tmp_path):
    for text in (RED, BLUE):
        await api.ingest(text, agent="a", data_dir=str(tmp_path))
    await _hide(tmp_path, RED)
    assert {text for text, _ in await _found(tmp_path)} == {BLUE}
    stores = await api._ensure_stores(str(tmp_path))
    for strategy in ("fast", "thorough", "minimal", "custom"):
        hits = await retrieve(
            ASK, strategy=strategy, agent="a", search_agents=["a"], limit=5,
            memory_layers=["vector", "archive"] if strategy == "custom" else None,
            sources={"vector": stores["vector"], "archive": stores["archive"]},
        )
        assert hits and not [h for h in hits if RED in h["text"]], strategy
    context = await answer_context(ASK, agent="a", data_dir=str(tmp_path), budget_tokens=2000)
    assert BLUE in context["context"] and RED not in context["context"]


@pytest.mark.asyncio
async def test_answer_context_does_not_bring_it_back_with_the_session(tmp_path):
    turns = [
        {"role": "user", "content": text, "session_id": "s1", "turn_index": n, "session_date": "2026-12-01"}
        for n, text in enumerate((RED, BLUE))
    ]
    await api.ingest(turns, agent="a", data_dir=str(tmp_path))
    await _hide(tmp_path, RED)
    context = await answer_context(ASK, agent="a", data_dir=str(tmp_path), budget_tokens=2000)
    assert BLUE in context["context"] and RED not in context["context"]


@pytest.mark.asyncio
async def test_a_restore_brings_it_back_and_the_archive_never_lost_it(tmp_path):
    await api.ingest(RED, agent="a", data_dir=str(tmp_path))
    row_id = await _hide(tmp_path, RED)
    assert await _found(tmp_path) == set()
    stores = await api._ensure_stores(str(tmp_path))
    assert len(await stores["archive"].search_fts("harbour")) == 1
    await stores["vector"].restore([row_id])
    assert {text for text, _ in await _found(tmp_path)} == {RED}


@pytest.mark.asyncio
async def test_hidden_memories_do_not_use_up_the_limit(tmp_path):
    for n in range(40):
        await api.ingest(f"harbour crane painted {n}", agent="a", data_dir=str(tmp_path))
    stores = await api._ensure_stores(str(tmp_path))
    for row in stores["vector"].rows_of("a", "TRUE"):
        await stores["vector"].supersede(row["id"], agent="a")
    last = "a long note about many other things that names the harbour crane once"
    await stores["archive"].record("conversation", {"content": last}, agent_name="a", summary=last[:80])
    assert len(await _found(tmp_path)) == 1


@pytest.mark.asyncio
async def test_an_expired_memory_is_not_found_by_its_words(tmp_path):
    items = [
        {"id": "1", "text": RED, "metadata": {"forget_after": time.time() - 60}},
        {"id": "2", "text": BLUE, "metadata": {"forget_after": time.time() + 3600}},
        {"id": "3", "text": "the harbour crane has a cabin", "metadata": {"forget_after": "soon"}},
    ]
    await api.ingest_batch(items, agent="a", data_dir=str(tmp_path))
    assert {text for text, _ in await _found(tmp_path)} == {BLUE, items[2]["text"]}


@pytest.mark.asyncio
async def test_the_same_words_kept_elsewhere_are_still_found(tmp_path):
    await api.ingest(RED, agent="a", data_dir=str(tmp_path))
    await api.ingest(RED, agent="b", data_dir=str(tmp_path))
    await _hide(tmp_path, RED)
    assert await _found(tmp_path) == set()
    assert {text for text, _ in await _found(tmp_path, agent="b")} == {RED}


@pytest.mark.asyncio
async def test_a_store_of_ones_own_without_the_new_keyword_still_works(tmp_path):
    for text in (RED, BLUE):
        await api.ingest(text, agent="a", data_dir=str(tmp_path))
    await _hide(tmp_path, RED)
    stores = await api._ensure_stores(str(tmp_path))

    class Plain:
        async def search_fts(self, query, limit=20):
            return await stores["archive"].search_fts(query, limit)

    hits = await retrieve(
        ASK, strategy="fast", agent="a", search_agents=["a"], limit=5,
        sources={"vector": stores["vector"], "archive": Plain()},
    )
    assert hits and not [h for h in hits if RED in h["text"]]
