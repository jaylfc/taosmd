"""Merging vector hits with word matches from the archive."""

import pytest

from taosmd.archive import ArchiveStore
from taosmd.retrieval import retrieve


class Vectors:
    """A vector store with fixed answers: ``[(id, text, similarity, archive id), ...]``."""

    def __init__(self, *rows):
        self.rows = rows

    async def search(self, query, limit=5, **_):
        return [
            {"id": i, "text": text, "similarity": sim, "created_at": 1.0,
             "metadata": {"agent": "me", "archive_span_id": span}}
            for i, text, sim, span in self.rows
        ][:limit]


async def _archive(tmp_path, *texts):
    arc = ArchiveStore(str(tmp_path / "archive"), str(tmp_path / "index.db"))
    await arc.init()
    ids = [
        await arc.record("a2a", {"from": "me", "body": t, "thread": "general"},
                         agent_name="me", app_id="general", summary=t[:200])
        for t in texts
    ]
    return arc, ids


async def _ask(strategy, vectors, arc, query="when was the harbour crane repaired"):
    hits = await retrieve(query, strategy=strategy, sources={"vector": vectors, "archive": arc},
                          limit=5, search_agents=["me"])
    return [(h["source"], h["source_id"]) for h in hits]


STRATEGIES = pytest.mark.parametrize("strategy", ["fast", "thorough", "custom"])


@pytest.mark.asyncio
@STRATEGIES
async def test_a_lone_unrelated_vector_hit_is_not_first(tmp_path, strategy):
    arc, ids = await _archive(tmp_path, "the harbour crane was repaired on monday", "harbour lights are on")
    got = await _ask(strategy, Vectors((9, "a rule about lunch", 0.08, None)), arc)
    assert got[0] == ("archive", str(ids[0]))
    assert ("vector", "9") in got  # kept
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_a_close_vector_hit_stays_near_the_top_without_a_shared_word(tmp_path, strategy):
    arc, _ = await _archive(tmp_path, "the harbour is quiet", "harbour lights are on", "a crane")
    got = await _ask(strategy, Vectors((9, "lifting gear works again since monday", 0.71, None)), arc)
    assert ("vector", "9") in got[:2]
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_similarity_is_not_compared_with_the_share_of_words(tmp_path, strategy):
    # One of six words matches: a share of 0.17 to 0.25, below the similarity of 0.4.
    arc, ids = await _archive(tmp_path, "the harbour is quiet")
    got = await _ask(strategy, Vectors((9, "a rule about lunch", 0.4, None)), arc,
                     query="when was the old harbour crane engine repaired")
    assert got == [("archive", str(ids[0])), ("vector", "9")]
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_a_vector_hit_whose_own_message_matched_is_first(tmp_path, strategy):
    # Two rows match. The vector belongs to the second one, so it ties with the first.
    arc, ids = await _archive(tmp_path, "the harbour crane was repaired on monday", "the harbour is quiet")
    got = await _ask(strategy, Vectors((9, "the harbour is quiet", 0.2, ids[1])), arc)
    assert got == [("vector", "9"), ("archive", str(ids[0]))]
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_a_right_answer_in_other_words_is_not_pushed_out(tmp_path, strategy):
    arc, _ = await _archive(tmp_path, *[f"harbour crane repaired, entry {n}" for n in range(9)])
    got = await _ask(strategy, Vectors((9, "lifting gear works again since monday", 0.45, None)), arc)
    assert ("vector", "9") in got[:2]
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_a_word_match_is_not_buried_under_many_vector_hits(tmp_path, strategy):
    arc, ids = await _archive(tmp_path, "the harbour crane was repaired on monday")
    vectors = Vectors(*[(n, f"some other matter {n}", 0.55 - n / 100, None) for n in range(20)])
    got = await _ask(strategy, vectors, arc)
    assert ("archive", str(ids[0])) in got[:3]
    await arc.close()


@pytest.mark.asyncio
@STRATEGIES
async def test_without_word_matches_the_vector_order_is_untouched(tmp_path, strategy):
    arc, _ = await _archive(tmp_path, "nothing that fits")
    vectors = Vectors((7, "a", 0.3, None), (8, "b", 0.05, None))
    assert await _ask(strategy, vectors, arc) == [("vector", "7"), ("vector", "8")]
    await arc.close()
