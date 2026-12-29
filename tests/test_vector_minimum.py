"""A vector hit counts for what its similarity says, not for being alone in its list."""
from __future__ import annotations

import pytest

from taosmd import api
from taosmd.retrieval import retrieve
from taosmd.vector_memory import SIMILARITY_SCALE, VectorMemory

LOW, TYPICAL = SIMILARITY_SCALE["minilm-onnx"]


class _Vectors:
    def __init__(self, *similarities, scale=(LOW, TYPICAL)):
        self.similarities, self.scale = similarities, scale

    def similarity_scale(self):
        return self.scale

    async def search(self, query, **_):
        return [{"id": i, "text": f"note number {i}", "similarity": s, "metadata": {}, "created_at": 1.0}
                for i, s in enumerate(self.similarities)]


class _Words:
    def __init__(self, count):
        self.count = count

    async def search_fts(self, query, limit=5):
        return [{"id": 100 + i, "summary": f"message {i} about harbour cranes", "data_json": "{}", "score": 0.5}
                for i in range(self.count)][:limit]


async def _sources(vectors, words, strategy, limit=3):
    hits = await retrieve("harbour cranes", strategy=strategy, limit=limit, fanout_k=3,
                          sources={"vector": vectors, "archive": _Words(words)})
    return [h["source"] for h in hits]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough", "minimal"])
async def test_an_unrelated_only_memory_is_no_answer(strategy):
    assert await _sources(_Vectors(0.084), 0, strategy) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough"])
async def test_a_weak_only_memory_does_not_push_word_matches_out(strategy):
    assert await _sources(_Vectors(LOW + 0.3 * (TYPICAL - LOW)), 3, strategy) == ["archive"] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough"])
async def test_a_good_only_memory_keeps_its_place(strategy):
    assert "vector" in (await _sources(_Vectors(0.84), 3, strategy))[:2]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough", "minimal"])
async def test_without_word_matches_a_weak_memory_above_the_minimum_is_shown(strategy):
    assert await _sources(_Vectors(0.4, LOW, 0.1), 0, strategy) == ["vector"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough"])
async def test_an_unknown_model_has_no_minimum(strategy):
    assert await _sources(_Vectors(0.084, scale=None), 0, strategy) == ["vector"]


@pytest.mark.parametrize("folder, options, known", [
    ("minilm-onnx", {}, True), ("arctic-embed-s", {}, True), ("my-own-model", {}, False),
    ("minilm-onnx", {"binary_quant": True}, False), ("minilm-onnx", {"late_interaction": True}, False),
])
def test_the_scale_belongs_to_the_model_and_the_measure(tmp_path, folder, options, known):
    store = VectorMemory(tmp_path / "v.db", embed_mode="onnx", onnx_path=str(tmp_path / folder), **options)
    assert store.similarity_scale() == (SIMILARITY_SCALE[folder] if known else None)


def test_the_hits_say_their_order():
    hits = api._with_place([{"confidence": 0.5}, {"confidence": 0.75}])
    assert [h["place"] for h in hits] == [1, 2]


# Every way to a vector hit: its similarity is the model's own cosine, never a merged or word score.
FUSIONS = ["boost", "rrf", "bm25_rrf"]


async def _store(tmp_path):
    store = VectorMemory(tmp_path / "v.db", embed_mode="onnx", onnx_path=str(tmp_path / "minilm-onnx"))

    async def embed(text, task=None):
        # The question lies at cosine 0.6 to "fits" and 0.1 to every other text.
        angle = {"harbour cranes": 1.0, "fits": 0.6}.get(text, 0.1)
        return [angle, (1 - angle ** 2) ** 0.5, 0.0]

    store.embed = embed
    await store.init()
    store._embed_mode = "onnx"  # without the model files init() turns to another mode
    assert store.similarity_scale() == (LOW, TYPICAL)
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize("fusion", FUSIONS)
@pytest.mark.parametrize("strategy", ["fast", "thorough", "minimal"])
async def test_every_fusion_hands_over_the_cosine(tmp_path, strategy, fusion):
    store = await _store(tmp_path)
    for text in ("fits", "far away", "far off"):
        await store.add(text)
    hits = await retrieve("harbour cranes", strategy=strategy, fusion=fusion, sources={"vector": store}, limit=5)
    assert [(h["text"], h["source_score"]) for h in hits] == [("fits", pytest.approx(0.6, abs=1e-3))]
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["fast", "thorough", "minimal"])
async def test_word_hits_of_a_store_without_its_model_are_not_weighed(tmp_path, strategy):
    store = await _store(tmp_path)
    for text in ("harbour master on duty today in the rain", "one", "two", "three"):
        await store.add(text)

    store.vectors_disabled = True  # as when the store belongs to another model
    assert store.similarity_scale() == (LOW, TYPICAL)
    raw = await store.search("harbour crane repaired by whom and when")
    assert raw and raw[0]["similarity"] < LOW, "the word score has to lie below the minimum here"
    hits = await retrieve("harbour crane repaired by whom and when", strategy=strategy, sources={"vector": store}, limit=5)
    assert [h["text"] for h in hits] == [raw[0]["text"]]
    await store.close()
