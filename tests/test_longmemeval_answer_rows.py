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
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"
READER_PATH = REPO_ROOT / "benchmarks" / "openai_reader.py"
RESCORE_PATH = REPO_ROOT / "benchmarks" / "longmemeval_rescore.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_runner():
    return _load_module("longmemeval_runner_answer_rows", RUNNER_PATH)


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
    judge = AsyncMock(return_value=correct)
    monkeypatch.setattr(mod, "score_answer_llm", judge)
    return judge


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
                                "queue_wait_ms": 1.0,
                                "upstream_ms": 2.0,
                                "job_id": "job-1",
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


def _fake_client(body):
    class _Response:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            return None

        def json(self):
            return body

    class _Client:
        async def post(self, url, **kwargs):
            return _Response()

    return _Client()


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
    assert row["schema_version"] == mod.SCHEMA_VERSION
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
    assert row["schema_version"] == mod.SCHEMA_VERSION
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
    assert row["schema_version"] == mod.SCHEMA_VERSION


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
    assert row["schema_version"] == mod.SCHEMA_VERSION
    # The string sent to the judge is the answer text stored on the row.
    judge = mod.score_answer_llm
    assert judge.await_args is not None
    assert judge.await_args.args[1] == row["answer"]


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
        assert row["schema_version"] == mod.SCHEMA_VERSION
        assert "answer" in row
        assert "reasoning_tokens" in row


def test_reader_meta_keys_match_runner_reads():
    """The meta keys the runner reads (prompt_tokens, reasoning_tokens and
    friends) are produced by the real llm_answer_product_openai, called
    through the real function with a fake HTTP client."""
    reader_mod = _load_module("openai_reader_answer_rows", READER_PATH)
    mod = _load_runner()
    reader = reader_mod.ReaderConfig(
        base_url="http://redacted/v1", model="gpt-4o-mini",
        temperature=0.0, max_tokens=None, reasoning_effort=None,
        api_key_env=None, system_prefix_file=None, endpoint_label=None,
        guidance_as_system=False, taostask_ref=None,
    )
    body = {
        "choices": [{"message": {
            "content": "the answer",
            "reasoning_content": "reasoning trace text",
        }}],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 22,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }
    answer, meta = asyncio.run(mod.llm_answer_product_openai(
        _fake_client(body), reader, "CTX", "QUESTION", "GUIDANCE"))
    assert answer == "the answer"
    assert {"prompt_tokens", "reasoning_tokens"} <= set(meta)
    assert meta["prompt_tokens"] == 11
    assert meta["reasoning_tokens"] == 5


DOC_KEYS = [
    "question_type", "limit", "generator", "judge", "rerank", "decompose",
    "self_verify", "assemble_tokens", "retrieve_limit", "fts_limit",
    "context_chars", "num_ctx", "retrieval_path", "graph_expansion",
    "streams", "date_frame", "context_mode", "reader_ctx_tokens",
    "reader_overhead_tokens", "reader_num_ctx", "answer_limit",
    "answer_neighbors", "reader_timeout", "product_environment",
    "answer_failures", "retrieval_delta", "metrics", "results", "writer",
    "reader_provenance", "reader_summary",
]

SUMMARY_KEYS = [
    "requests", "empty_answers", "finish_reason_length",
    "empty_answer_rate", "finish_reason_length_rate",
    "wall_ms_p50", "wall_ms_p95", "upstream_ms_n",
    "upstream_ms_p50", "upstream_ms_p95",
    "loop_rate", "loop_answers",
]


@pytest.mark.asyncio
async def test_result_document_and_summary_keys_are_unchanged(monkeypatch,
                                                              tmp_path):
    """Top-level results document keys and reader summary keys stay pinned to
    the pre-change list; a silent shape change fails here."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True, product=True,
                     answer_text="OPENAI ANSWER TEXT", reasoning_tokens=42)
    assert set(doc) == set(DOC_KEYS)
    assert set(doc["reader_summary"]) == set(SUMMARY_KEYS)


ROW_KEY_ORDER = [
    "idx", "question_type", "question", "question_id", "gold_answer",
    "correct", "retrieved_chars", "context_chars", "retrieval_delta",
    "answer", "reasoning_tokens", "schema_version",
]


@pytest.mark.asyncio
async def test_result_row_keys_keep_existing_order_with_answer_rows_last(
        monkeypatch, tmp_path):
    """answer, reasoning_tokens and schema_version are appended after the
    existing row keys; existing fields keep their relative order."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True)
    assert list(doc["results"][0]) == ROW_KEY_ORDER


ROW_KEY_ORDER_WITH_PRODUCT = [
    "idx", "question_type", "question", "question_id", "gold_answer",
    "correct", "retrieved_chars", "context_chars", "retrieval_delta",
    "product", "answer", "reasoning_tokens", "schema_version",
]


@pytest.mark.asyncio
async def test_result_row_keys_with_product_keep_answer_rows_last(
        monkeypatch, tmp_path):
    """With product_meta present, product sits between retrieval_delta and
    answer, and answer, reasoning_tokens and schema_version remain last."""
    mod = _load_runner()
    doc = await _run(mod, monkeypatch, tmp_path, llm=True, product=True,
                     answer_text="OPENAI ANSWER TEXT", reasoning_tokens=42)
    assert list(doc["results"][0]) == ROW_KEY_ORDER_WITH_PRODUCT


def test_rescore_gate_refuses_unversioned_row():
    """The rescore gate refuses a row with no schema_version (exit 2); it does
    not treat such a row as schema 1. A schema-2 row passes the same gate."""
    mod = _load_runner()
    assert mod.SCHEMA_VERSION == 2
    # A row written by an older runner lacks schema_version and is refused by
    # benchmarks/longmemeval_rescore.py: any row whose schema_version is not 2
    # (a missing key reads as None) fails the gate.
    rescore = _load_module("longmemeval_rescore_answer_rows", RESCORE_PATH)
    old_row = {
        "idx": 0,
        "question_type": "temporal",
        "question": "When did I move?",
        "question_id": "q1",
        "gold_answer": "in May",
        "correct": False,
        "answer": "an answer",
        "reasoning_tokens": None,
        "retrieved_chars": 10,
        "context_chars": 10,
        "retrieval_delta": None,
    }
    with pytest.raises(SystemExit) as exc:
        rescore._check_rows([old_row])
    assert exc.value.code == 2
    # A schema-2 row passes the same gate.
    rescore._check_rows([dict(old_row, schema_version=mod.SCHEMA_VERSION)])
