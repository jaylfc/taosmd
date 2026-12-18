"""Product-mode overflow fix on the OpenAI reader path (fix-forward #917).

The OpenAI-compatible reader manages its own context window and reports
prompt_tokens in the response, so the runner must not issue Ollama tokenize
requests to the reader endpoint, and an unset prompt_tokens must not crash the
run summary. Fake HTTP only, no network.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from taosmd import api as taosmd_api

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "locomo_runner.py"
READER_URL = "http://reader.invalid:30180"


def _load_runner():
    spec = importlib.util.spec_from_file_location("locomo_runner_overflow_fix", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ENV = {"recipe": "r1", "embedder": "fake-embed", "reranker": None, "reranker_available": True,
       "fusion": "boost", "strategy": "thorough", "candidate_top_k": None}


class _Resp:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _Client:
    def __init__(self, body):
        self.calls = []
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aclose(self):
        pass

    async def post(self, url, json=None, headers=None, **kw):
        self.calls.append({"url": url, "json": json})
        if url.endswith("/v1/chat/completions"):
            return _Resp(self.body)
        return _Resp({"response": "beagle"})


def _openai_body(*, usage=True):
    body = {"choices": [{"message": {"role": "assistant", "content": "beagle"},
                         "finish_reason": "stop"}]}
    if usage:
        body["usage"] = {"prompt_tokens": 900, "completion_tokens": 40}
    return body


def _conv():
    words = " ".join(f"w{k}" for k in range(40))
    return {"sample_id": "conv-1", "conversation": {
        "speaker_a": "Ann", "speaker_b": "Bo",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": words}],
    }, "qa": [{"question": "What breed is Rex?", "answer": "beagle", "category": 1,
              "evidence": ["D1:1"]}]}


@pytest.fixture
def mod(monkeypatch):
    for var in ("TAOSMD_CONTEXT_MODE", "TAOSMD_PRODUCT_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    m = _load_runner()
    orig = taosmd_api._ensure_stores

    async def ensure(data_dir=None):
        stores = await orig(data_dir)

        async def fake_embed(text, task="search_document"):
            return [0.1] * 8

        stores["vector"].embed = fake_embed
        return stores

    async def env(data_dir, agent="bench_eval"):
        return dict(ENV)

    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    monkeypatch.setattr(taosmd_api, "_ensure_stores", ensure)
    monkeypatch.setattr(m, "product_environment", env)
    return m


def _run(mod, monkeypatch, tmp_path, client):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    monkeypatch.setattr(mod.httpx, "AsyncClient", lambda **kw: client)
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out),
        "--context", "product", "--reader-ctx-tokens", "100000", "--answer-limit", "24",
        "--concurrency", "1", "--llm-backend", "openai", "--llm-server-url", READER_URL,
        "--model", "qwen4"])
    rc = asyncio.run(mod.run(args))
    return rc, json.loads(out.read_text())


def test_openai_reader_path_posts_once_without_ollama_tokenize(mod, monkeypatch, tmp_path):
    """The OpenAI reader sends its chat request; no /api/tokenize or /api/generate."""
    client = _Client(_openai_body())
    rc, doc = _run(mod, monkeypatch, tmp_path, client)
    assert rc == 0
    reader_calls = [c for c in client.calls if c["url"].endswith("/v1/chat/completions")]
    token_calls = [c for c in client.calls
                   if c["url"].endswith(("/api/tokenize", "/api/generate"))]
    assert len(reader_calls) == 1
    assert token_calls == []


def test_openai_reader_without_usage_does_not_crash_summary(mod, monkeypatch, tmp_path):
    """A reader response without usage yields prompt_tokens None, which is guarded."""
    client = _Client(_openai_body(usage=False))
    rc, doc = _run(mod, monkeypatch, tmp_path, client)
    assert rc == 0
    assert doc["meta"]["max_prompt_tokens"] == 0
