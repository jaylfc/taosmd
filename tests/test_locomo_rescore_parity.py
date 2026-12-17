"""benchmarks/locomo_rescore.py: --out, judge provenance, per-row resume.

All judge traffic goes through a fake client (no network). The rescore must
refuse to overwrite the input, record model/digest/prompt sha provenance,
resume after an interrupted run judging only remaining rows, refuse when the
input sha differs, and never modify the input file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks import locomo_rescore as rescore  # noqa: E402


class _Resp:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")

    def json(self):
        return self._body


class _FakeClient:
    """Fake httpx.AsyncClient for the judge.

    ``verdicts`` are served in order; the entry "RAISE" raises an exception.
    ``tags`` is what GET /api/tags returns.
    """

    def __init__(self, verdicts, tags=None):
        self.verdicts = list(verdicts)
        self.posts = []
        self.gets = []
        self.tags = tags if tags is not None else {"models": []}

    async def post(self, url, json=None, timeout=30):
        self.posts.append((url, json))
        v = self.verdicts.pop(0) if self.verdicts else "NO"
        if v == "RAISE":
            raise RuntimeError("boom")
        return _Resp(200, {"response": v})

    async def get(self, url, timeout=30):
        self.gets.append(url)
        return _Resp(200, self.tags)

    async def aclose(self):
        return None


def _row(idx, question, reference, predicted, category=1):
    return {
        "idx": idx,
        "question": question,
        "reference": reference,
        "predicted": predicted,
        "category": category,
        "judge": 0.0,
        "f1": 0.0,
    }


ROWS = [
    _row(0, "When?", "May 2023", "May 2023", category=2),
    _row(1, "Where?", "Leeds", "Leeds", category=1),
    _row(2, "Who?", "Alice", "Bob", category=1),
    _row(3, "What?", "A bike", "A bike", category=1),
]


def _write_input(tmp_path, rows=None, name="run.json"):
    doc = {"model": "gen", "results": [dict(r) for r in (rows or ROWS)]}
    path = tmp_path / name
    path.write_text(json.dumps(doc, indent=2))
    return path


async def _rescore(path, client, **kw):
    kw.setdefault("model", "judge-a:latest")
    kw.setdefault("url", "http://judge.invalid")
    return await rescore.rescore(path, client=client, **kw)


def _prompts(client):
    return [p["prompt"] for _, p in client.posts]


def _out(path, model="judge-a:latest"):
    return rescore.default_out_path(path, model)


@pytest.mark.asyncio
async def test_out_equal_to_input_refused(tmp_path):
    src = _write_input(tmp_path)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]), out=src)
    assert exc.value.code == 2


@pytest.mark.asyncio
async def test_provenance_has_model_digest_and_prompt_sha(tmp_path):
    src = _write_input(tmp_path)
    before = src.read_bytes()
    tags = {"models": [{"name": "judge-a:latest", "digest": "sha256:abc123"}]}
    client = _FakeClient(["YES", "YES", "NO", "YES"], tags=tags)
    code = await _rescore(src, client)
    assert code == 0
    assert src.read_bytes() == before, "input must never be modified"

    out = _out(src)
    doc = json.loads(out.read_text())
    prov = doc["rejudge"]["judge-a:latest"]["provenance"]
    assert prov["model"] == "judge-a:latest"
    assert prov["digest"] == "sha256:abc123"
    assert prov["judge_url"] == "http://judge.invalid"
    want_prompt = hashlib.sha256(rescore.JUDGE_PROMPT.encode()).hexdigest()
    assert prov["prompt_sha256"] == want_prompt
    assert prov["rescore_source"]["file"] == src.name
    assert prov["rescore_source"]["sha256"] == hashlib.sha256(before).hexdigest()

    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [True, True, False, True]
    # original fields preserved
    assert [r["question"] for r in doc["results"]] == [r["question"] for r in ROWS]


@pytest.mark.asyncio
async def test_interrupted_run_resumes_and_judges_only_the_rest(tmp_path):
    src = _write_input(tmp_path)
    before = src.read_bytes()
    # Two rows succeed, third raises -> stops with exit 1.
    first = _FakeClient(["YES", "YES", "RAISE"])
    assert await _rescore(src, first) == 1
    out = _out(src)
    partial = json.loads(out.read_text())
    judged = [r for r in partial["results"] if (r.get("rejudge") or {}).get("judge-a:latest", {}).get("correct") is not None]
    assert len(judged) == 2

    # Resume: only remaining rows should be judged.
    second = _FakeClient(["NO", "YES"])
    assert await _rescore(src, second) == 0
    assert len(second.posts) == 2
    doc = json.loads(out.read_text())
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [True, True, False, True]
    assert src.read_bytes() == before

    # A complete run makes no judge calls.
    third = _FakeClient([])
    assert await _rescore(src, third) == 0
    assert third.posts == []


@pytest.mark.asyncio
async def test_different_input_sha_refuses_resume(tmp_path):
    src = _write_input(tmp_path)
    assert await _rescore(src, _FakeClient(["YES", "RAISE"])) == 1
    changed = [dict(r) for r in ROWS]
    changed[0]["question"] = "Changed?"
    _write_input(tmp_path, rows=changed)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]))
    assert exc.value.code == 2


@pytest.mark.asyncio
async def test_input_bytes_unchanged(tmp_path):
    src = _write_input(tmp_path)
    before = src.read_bytes()
    client = _FakeClient(["YES", "NO", "YES", "NO"])
    await _rescore(src, client)
    assert src.read_bytes() == before


def test_cli_parses_out_flag():
    p = rescore.build_parser()
    a = p.parse_args(["run.json", "--rejudge-model", "m", "--out", "o.json"])
    assert a.results_json == "run.json"
    assert a.rejudge_model == "m"
    assert a.out == "o.json"
