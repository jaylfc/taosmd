"""longmemeval_runner.py --no-inline-judge: generate and save answers, judge later.

With the flag the runner never calls a judge: every row keeps the answer text
(plus question_id and gold, so a separate rescore run can judge it), the
correctness fields are null, and the summary says judging is pending. Without
the flag the judge is called exactly as before.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"
sys.path.insert(0, str(REPO_ROOT))


def _load_runner():
    spec = importlib.util.spec_from_file_location("longmemeval_runner_no_inline_judge",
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
        return {"context": ""}


class _CapturingClient:
    """Fake httpx.AsyncClient: records every POST payload, serves canned replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []

    async def post(self, url, json=None, timeout=30):
        self.payloads.append(json)
        content = self.replies.pop(0) if self.replies else "INCORRECT"
        resp = MagicMock()
        resp.status_code = 200
        resp.json = MagicMock(return_value={"message": {"content": content}})
        return resp

    async def aclose(self):
        return None


ITEMS = [
    {"question_id": "q1", "question_type": "temporal", "question": "When did I move?",
     "answer": "in May",
     "haystack_sessions": [[{"role": "user", "content": "I moved in May."}]],
     "haystack_dates": ["2023/05/20 (Sat) 02:21"]},
    {"question_id": "q2_abs", "question_type": "single-session-user",
     "question": "What is my cat called?", "answer": "not mentioned",
     "haystack_sessions": [[{"role": "user", "content": "I have a dog."}]],
     "haystack_dates": ["2023/05/21 (Sun) 02:21"]},
]


def _args(tmp_path, *, llm=True, no_inline_judge=False, with_flag_attr=True):
    base = dict(limit=len(ITEMS), type=None, llm=llm, graph_expansion=0,
                retrieval_path="retrieve", report_retrieval_delta=False,
                out=str(tmp_path / "out.json"), writer_url=None,
                writer_model="default")
    if with_flag_attr:
        base["no_inline_judge"] = no_inline_judge
    return type("Args", (), base)


def _install(mod, monkeypatch, client):
    monkeypatch.setattr(mod, "load_dataset", lambda: [dict(i) for i in ITEMS])
    monkeypatch.setattr(mod, "VectorMemory", lambda **kw: _FakeVectorMemory())
    monkeypatch.setattr(mod, "ArchiveStore", lambda **kw: _FakeArchive())
    monkeypatch.setattr(mod, "TemporalKnowledgeGraph", lambda **kw: _FakeKG())
    monkeypatch.setattr(mod, "ContextAssembler", _FakeAssembler)
    monkeypatch.setattr(mod, "process_conversation_turn",
                        AsyncMock(return_value={"method": "regex"}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)


def _judge_payloads(mod, client):
    heads = (mod.JUDGE_PROMPT.split("\n", 1)[0], mod.ABSTENTION_JUDGE_PROMPT.split("\n", 1)[0])
    return [p for p in client.payloads
            if any(p["messages"][-1]["content"].startswith(h) for h in heads)]


def test_parser_accepts_no_inline_judge_default_off():
    mod = _load_runner()
    assert mod.build_parser().parse_args([]).no_inline_judge is False
    assert mod.build_parser().parse_args(["--no-inline-judge"]).no_inline_judge is True


@pytest.mark.asyncio
async def test_no_inline_judge_never_calls_a_judge(monkeypatch, tmp_path):
    mod = _load_runner()
    client = _CapturingClient(["I moved in May.", "You never mentioned a cat."])
    _install(mod, monkeypatch, client)
    await mod.run_benchmark(args=_args(tmp_path, no_inline_judge=True))
    doc = json.loads((tmp_path / "out.json").read_text())

    assert _judge_payloads(mod, client) == []
    assert len(client.payloads) == 2  # the two reader calls only

    rows = doc["results"]
    assert [r["answer"] for r in rows] == ["I moved in May.", "You never mentioned a cat."]
    assert [r["correct"] for r in rows] == [None, None]
    assert [r["question_id"] for r in rows] == ["q1", "q2_abs"]
    assert [r["gold_answer"] for r in rows] == ["in May", "not mentioned"]
    assert all(r["schema_version"] == mod.SCHEMA_VERSION for r in rows)

    assert doc["judging"] == "pending"
    assert doc["judge"] is None
    m = doc["metrics"]
    assert m["n"] == 2
    assert m["correct"] is None
    assert m["accuracy"] is None
    assert m["abstention_correct"] is None
    assert m["abstention_total"] == 1
    assert all(v["correct"] is None for v in m["by_type"].values())


@pytest.mark.asyncio
async def test_default_still_judges_inline(monkeypatch, tmp_path):
    mod = _load_runner()
    client = _CapturingClient(["I moved in May.", "CORRECT",
                               "You never mentioned a cat.", "CORRECT"])
    _install(mod, monkeypatch, client)
    await mod.run_benchmark(args=_args(tmp_path, with_flag_attr=False))
    doc = json.loads((tmp_path / "out.json").read_text())

    assert len(_judge_payloads(mod, client)) == 2
    assert [r["correct"] for r in doc["results"]] == [True, True]
    assert "judging" not in doc
    assert doc["metrics"]["correct"] == 2


@pytest.mark.asyncio
async def test_no_inline_judge_without_llm_is_refused(monkeypatch, tmp_path):
    mod = _load_runner()
    client = _CapturingClient([])
    _install(mod, monkeypatch, client)
    with pytest.raises(SystemExit) as exc:
        await mod.run_benchmark(args=_args(tmp_path, llm=False, no_inline_judge=True))
    assert exc.value.code == 2
    assert not (tmp_path / "out.json").exists()
