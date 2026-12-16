"""LongMemEval result rows record the reader's answer text and reasoning length.

Every row carries:

- ``answer``: the reader's final answer text exactly as scored (answer content
  only, never reasoning_content),
- ``reasoning_tokens``: the reasoning token count when known (openai backend),
  else None,
- ``schema_version``: a row-level schema version (2) so a rejudge tool can tell
  new answer-bearing rows from old rows (which have neither) and refuse them
  with a clear message.

Existing row fields are unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"
SCHEMA_VERSION = 2


def _load_runner():
    spec = importlib.util.spec_from_file_location("longmemeval_runner_answer_rows",
                                                  RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeVectorMemory:
    async def init(self, http_client=None):
        return None

    async def add(self, text, metadata=None):
        return 1

    async def search(self, query, limit=5, hybrid=True, fusion="boost",
                     project=None, search_agents=None):
        return []

    async def close(self):
        return None


class _FakeArchive:
    async def init(self):
        return None

    async def record(self, event_type, data, agent_name=None, app_id=None,
                     summary="", project=None):
        return 1

    async def search_fts(self, term, limit=5):
        return []

    async def close(self):
        return None


class _FakeKG:
    async def init(self):
        return None

    async def close(self):
        return None


class _FakeAssembler:
    def __init__(self, kg=None, archive=None):
        pass

    async def assemble(self, query, depth="auto", max_total_tokens=4000):
        return {"context": "ASSEMBLER_CONTEXT"}


ENV = {"recipe": "r1", "embedder": "fake-embed", "reranker_available": True}


def _make_args(tmp_path=None, **overrides):
    base = dict(
        limit=1,
        type=None,
        llm=False,
        graph_expansion=0,
        retrieval_path="retrieve",
        report_retrieval_delta=False,
        out=str(tmp_path / "out.json") if tmp_path else "",
        writer_url=None,
        writer_model="default",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


_ITEM = {
    "question_id": "q1",
    "question": "What did the reader answer?",
    "question_type": "temporal",
    "answer": "the gold answer",
    "question_date": "2023/06/10 (Sat) 10:00",
    "haystack_dates": ["2023/05/20 (Sat) 02:21"],
    "haystack_sessions": [[{"role": "user",
                            "content": "The reader answered the reader's final answer."}]],
}


async def _install_stores(mod, monkeypatch):
    monkeypatch.setattr(mod, "TemporalKnowledgeGraph", lambda **kw: _FakeKG())
    monkeypatch.setattr(mod, "ArchiveStore", lambda **kw: _FakeArchive())
    monkeypatch.setattr(mod, "VectorMemory", lambda **kw: _FakeVectorMemory())
    monkeypatch.setattr(mod, "ContextAssembler", _FakeAssembler)
    monkeypatch.setattr(mod, "retrieve_context", AsyncMock(return_value="FAKE CONTEXT"))
    monkeypatch.setattr(mod, "process_conversation_turn",
                        AsyncMock(return_value={"method": "regex"}))


async def _install_judge(mod, monkeypatch, correct=True):
    monkeypatch.setattr(mod, "score_answer_llm", AsyncMock(return_value=correct))


async def _run(mod, monkeypatch, tmp_path, *, llm=True,
               answer_text="the reader's final answer", product=False,
               reasoning_tokens=None):
    monkeypatch.setattr(mod, "load_dataset", lambda: [_ITEM])
    await _install_stores(mod, monkeypatch)
    await _install_judge(mod, monkeypatch)

    if product:
        monkeypatch.setattr(mod, "ingest_haystack_product",
                            AsyncMock(return_value={"ok": True}))
        monkeypatch.setattr(mod, "build_product_context",
                            AsyncMock(return_value={
                                "context": "PRODUCT CTX",
                                "guidance": "PRODUCT GUIDANCE",
                                "included": [{"session_id": "s0", "span": "whole",
                                              "tokens": 5,
                                              "turns": [{"session_id": "s0",
                                                         "turn_index": 0}]}],
                                "dropped": [],
                                "tokens_used": 5, "sessions_dropped": 0,
                                "sessions_included": 1, "sessions_trimmed": 0,
                                "hits_total": 5, "budget_available": 100_000,
                                "expanded": False,
                            }))
        monkeypatch.setattr(mod, "product_environment",
                            AsyncMock(return_value=dict(ENV)))
        monkeypatch.setattr(mod, "llm_answer_product_openai",
                            AsyncMock(return_value=(answer_text, {
                                "finish_reason": "stop", "prompt_tokens": 7,
                                "completion_tokens": 9,
                                "reasoning_tokens": reasoning_tokens,
                                "reasoning_tokens_source": ("usage"
                                                            if reasoning_tokens is not None
                                                            else None),
                                "answer_tokens": 7,
                                "wall_ms": 10.0,
                            })))
    else:
        monkeypatch.setattr(mod, "llm_answer", AsyncMock(return_value=answer_text))

    overrides = dict(llm=llm, out=str(tmp_path / "out.json"))
    if product:
        overrides.update(context="product", reader_ctx_tokens=100_000,
                         llm_backend="openai",
                         llm_server_url="http://redacted/v1",
                         model="gpt-4o-mini")
    await mod.run_benchmark(args=_make_args(tmp_path, **overrides))
    return json.loads((tmp_path / "out.json").read_text())


@pytest.mark.asyncio
async def test_row_records_answer_text_and_schema_version(monkeypatch, tmp_path):
    """LLM path: the row stores the scored answer text, no reasoning tokens
    (ollama reports none), and schema version 2; existing fields unchanged."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True,
                     answer_text="the reader's final answer")
    row = doc["results"][0]
    assert row["answer"] == "the reader's final answer"
    assert row["reasoning_tokens"] is None
    assert row["schema_version"] == SCHEMA_VERSION
    assert row["idx"] == 0
    assert row["question_type"] == "temporal"
    assert row["question"] == _ITEM["question"]
    assert row["correct"] is True
    assert row["retrieved_chars"] == len("FAKE CONTEXT")
    assert row["context_chars"] == len("FAKE CONTEXT")
    assert row["retrieval_delta"] is None


@pytest.mark.asyncio
async def test_non_llm_row_has_empty_answer_and_none_reasoning_tokens(monkeypatch,
                                                                      tmp_path):
    """No reader was involved: empty answer text, no reasoning tokens, still
    schema version 2 (distinguishes the row from an old unversioned row)."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=False)
    row = doc["results"][0]
    assert row["answer"] == ""
    assert row["reasoning_tokens"] is None
    assert row["schema_version"] == SCHEMA_VERSION
    assert row["correct"] is False


@pytest.mark.asyncio
async def test_product_openai_row_records_reasoning_tokens(monkeypatch, tmp_path):
    """openai backend: the row stores the answer content and the reasoning
    token count from the reader meta, plus schema version 2."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True, product=True,
                     answer_text="OPENAI ANSWER TEXT", reasoning_tokens=42)
    row = doc["results"][0]
    assert row["answer"] == "OPENAI ANSWER TEXT"
    assert row["reasoning_tokens"] == 42
    assert row["schema_version"] == SCHEMA_VERSION


@pytest.mark.asyncio
async def test_answer_is_content_only_never_reasoning_content(monkeypatch, tmp_path):
    """The recorded answer is the message content; the reasoning trace (tracked
    separately in reasoning_tokens) is never scored or stored as the answer."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True, product=True,
                     answer_text="FINAL ANSWER TEXT", reasoning_tokens=9)
    row = doc["results"][0]
    assert row["answer"] == "FINAL ANSWER TEXT"
    assert row["answer"] != "reasoning trace text"
    assert row["reasoning_tokens"] == 9
    assert row["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize("llm,product", [(True, False), (False, False),
                                         (True, True)])
@pytest.mark.asyncio
async def test_every_row_has_schema_version_and_answer(monkeypatch, tmp_path,
                                                       llm, product):
    """Every result row, in every mode, carries answer, reasoning_tokens and
    schema_version so a rejudge tool can identify new rows."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=llm, product=product)
    assert doc["results"], "expected at least one result row"
    for row in doc["results"]:
        assert row["schema_version"] == SCHEMA_VERSION
        assert "answer" in row
        assert "reasoning_tokens" in row
