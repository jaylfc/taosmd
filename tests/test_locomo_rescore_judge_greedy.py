"""Every LoCoMo rescore judge call decodes greedily (temperature 0).

Without options Ollama samples at the judge model's default temperature, so
the same prompt can return YES on one call and NO on the next.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks import locomo_rescore, locomo_rescore_resume, locomo_rescore_streaming  # noqa: E402

REC = {"question": "q?", "reference": "r", "predicted": "p"}


class _Resp:
    def raise_for_status(self):
        return None

    def json(self):
        return {"response": "YES"}


class _Client:
    def __init__(self):
        self.payloads = []

    async def post(self, url, json=None, timeout=None):
        self.payloads.append(json)
        return _Resp()


def _assert_greedy(client):
    assert len(client.payloads) == 1
    assert client.payloads[0]["options"]["temperature"] == 0.0


def test_locomo_rescore_judge_is_greedy():
    c = _Client()
    v = asyncio.run(locomo_rescore._call_ollama_judge(c, "http://j", "judge", REC))
    assert v == 1.0
    _assert_greedy(c)


def test_locomo_rescore_resume_judge_is_greedy():
    c = _Client()
    v = asyncio.run(locomo_rescore_resume.judge_one(c, "http://j", "judge", REC, 30, asyncio.Semaphore(1)))
    assert v == 1.0
    _assert_greedy(c)


def test_locomo_rescore_streaming_judge_is_greedy():
    c = _Client()
    status, v = asyncio.run(locomo_rescore_streaming.call_judge(c, "http://j", "judge", REC, 30))
    assert (status, v) == ("OK", 1.0)
    _assert_greedy(c)
