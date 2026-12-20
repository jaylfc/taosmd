import asyncio

import httpx

import taosmd.llm_complete as llm_complete_mod
from taosmd.llm_rerank import llm_listwise_rerank
from taosmd.retrieval import retrieve


def _candidates():
    return [
        {"id": "a", "text": "alpha", "rrf_score": 1.0},
        {"id": "b", "text": "beta", "rrf_score": 0.9},
    ]


def test_llm_listwise_rerank_passes_data_dir(monkeypatch, tmp_path):
    calls = []

    async def fake_llm_complete(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return "1,2"

    monkeypatch.setattr(llm_complete_mod, "llm_complete", fake_llm_complete)

    result = asyncio.run(
        llm_listwise_rerank(
            client=httpx.AsyncClient(),
            ollama_url="http://ollama.test",
            rerank_model="qwen3:4b",
            query="which one?",
            candidates=_candidates(),
            top_k=2,
            data_dir=tmp_path,
        )
    )

    assert [hit["id"] for hit in result] == ["a", "b"]
    assert len(calls) == 1
    assert calls[0]["kwargs"].get("data_dir") == tmp_path


def test_retrieve_threads_data_dir_to_llm_reranker(monkeypatch, tmp_path):
    calls = []

    async def fake_llm_complete(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return "1,2"

    monkeypatch.setattr(llm_complete_mod, "llm_complete", fake_llm_complete)

    class VectorSource:
        async def search(self, query, limit=10, **kwargs):
            return [
                {"id": "v1", "text": "alpha", "similarity": 0.9, "metadata": {}, "created_at": 1.0},
                {"id": "v2", "text": "beta", "similarity": 0.8, "metadata": {}, "created_at": 1.0},
            ]

    result = asyncio.run(
        retrieve(
            "which one?",
            strategy="thorough",
            sources={"vector": VectorSource()},
            limit=2,
            llm_reranker={
                "client": httpx.AsyncClient(),
                "ollama_url": "http://ollama.test",
                "model": "qwen3:4b",
            },
            data_dir=tmp_path,
        )
    )

    assert len(result) == 2
    assert len(calls) == 1
    assert calls[0]["kwargs"].get("data_dir") == tmp_path
