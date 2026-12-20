"""benchmarks/longmemeval_rescore.py: score saved LongMemEval answers afterwards.

All judge traffic goes through a fake client (no network). The strict protocol
must send exactly the runner's JUDGE_PROMPT / ABSTENTION_JUDGE_PROMPT, apply the
runner's no-judge gate, write a new file (never the input), resume after an
interruption, and record judge provenance.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks import longmemeval_rescore as rescore  # noqa: E402
from benchmarks import longmemeval_runner as runner  # noqa: E402


class _Resp:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class _FakeClient:
    """Fake httpx.AsyncClient for the judge.

    ``verdicts`` are served in order; the entry "FAIL" answers HTTP 500.
    ``tags`` is what GET /api/tags returns.
    """

    def __init__(self, verdicts, tags=None):
        self.verdicts = list(verdicts)
        self.posts = []
        self.gets = []
        self.tags = tags if tags is not None else {"models": []}

    async def post(self, url, json=None, timeout=30):
        self.posts.append((url, json))
        v = self.verdicts.pop(0) if self.verdicts else "INCORRECT"
        if v == "FAIL":
            return _Resp(500, {})
        return _Resp(200, {"message": {"content": v}})

    async def get(self, url, timeout=30):
        self.gets.append(url)
        return _Resp(200, self.tags)

    async def aclose(self):
        return None


def _row(idx, qid, qtype, question, gold, answer, **extra):
    row = {"idx": idx, "question_type": qtype, "question": question,
           "question_id": qid, "gold_answer": gold, "correct": None,
           "answer": answer, "reasoning_tokens": None, "schema_version": 2,
           "retrieved_chars": 10, "context_chars": 10, "retrieval_delta": None}
    row.update(extra)
    return row


ROWS = [
    _row(0, "q1", "temporal", "When did I move?", "in May", "You moved in May."),
    _row(1, "q2", "temporal", "Where do I live?", "Leeds", "I don't know."),
    _row(2, "q3_abs", "single-session-user", "Cat name?", "not mentioned",
         "You never mentioned a cat."),
    _row(3, "q4", "multi-session", "How many bikes?", "3", "Two bikes."),
    _row(4, "q5", "multi-session", "Which city?", "Paris", "",
         product={"answer_error": "timeout"}),
]


def _write_input(tmp_path, rows=None, name="run.json"):
    doc = {"judge": None, "judging": "pending", "generator": "qwen4",
           "metrics": {"n": len(rows or ROWS), "correct": None},
           "results": [dict(r) for r in (rows or ROWS)]}
    path = tmp_path / name
    path.write_text(json.dumps(doc, indent=2))
    return path


async def _rescore(path, client, **kw):
    kw.setdefault("model", "judge-a:latest")
    kw.setdefault("url", "http://judge.invalid")
    kw.setdefault("protocol", "strict")
    return await rescore.rescore(path, client=client, **kw)


def _prompts(client):
    return [p["messages"][-1]["content"] for _, p in client.posts]


@pytest.mark.asyncio
async def test_strict_sends_runner_prompts_and_applies_the_gate(tmp_path):
    src = _write_input(tmp_path)
    before = src.read_bytes()
    client = _FakeClient(["CORRECT", "CORRECT", "INCORRECT"])
    code = await _rescore(src, client)
    assert code == 0
    assert src.read_bytes() == before, "input must never be modified"

    # Judge calls only for q1, q3_abs, q4: the IDK answer and the failed
    # reader call are scored incorrect without a call, as the runner does.
    assert _prompts(client) == [
        runner.JUDGE_PROMPT.format(question="When did I move?", gold="in May",
                                   predicted="You moved in May."),
        runner.ABSTENTION_JUDGE_PROMPT.format(question="Cat name?", gold="not mentioned",
                                              predicted="You never mentioned a cat."),
        runner.JUDGE_PROMPT.format(question="How many bikes?", gold="3",
                                   predicted="Two bikes."),
    ]
    for url, payload in client.posts:
        assert url == "http://judge.invalid/api/chat"
        assert payload["model"] == "judge-a:latest"

    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    doc = json.loads(out.read_text())
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [True, False, True, False, False]
    # the saved answers and the original fields are carried through untouched
    assert [r["answer"] for r in doc["results"]] == [r["answer"] for r in ROWS]

    s = doc["rejudge"]["judge-a:latest"]["summary"]
    assert s["complete"] is True
    assert s["n"] == 5 and s["correct"] == 2
    assert s["accuracy"] == pytest.approx(40.0)
    assert s["by_type"]["temporal"] == {"correct": 1, "total": 2, "accuracy": 50.0}
    assert s["by_type"]["multi-session"]["correct"] == 0
    assert s["abstention"] == {"correct": 1, "total": 1, "accuracy": 100.0}
    # answerable = 4 non-_abs rows; q2 (IDK) and q5 (empty) declined
    fa = s["false_abstention"]
    assert fa["count"] == 2 and fa["answerable"] == 4
    assert fa["rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_provenance_records_model_digest_protocol_and_prompt_sha(tmp_path):
    src = _write_input(tmp_path)
    tags = {"models": [{"name": "judge-a:latest", "digest": "abc123"},
                       {"name": "other:1b", "digest": "zzz"}]}
    client = _FakeClient(["CORRECT"] * 3, tags=tags)
    assert await _rescore(src, client) == 0
    doc = json.loads(rescore.default_out_path(src, "judge-a:latest", "strict").read_text())
    prov = doc["rejudge"]["judge-a:latest"]["provenance"]
    assert prov["model"] == "judge-a:latest"
    assert prov["digest"] == "abc123"
    assert prov["protocol"] == "strict"
    want = {
        "judge": hashlib.sha256(runner.JUDGE_PROMPT.encode()).hexdigest(),
        "abstention": hashlib.sha256(runner.ABSTENTION_JUDGE_PROMPT.encode()).hexdigest(),
    }
    assert prov["prompt_sha256"] == want
    assert prov["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert "judge.invalid" not in json.dumps(prov), "judge host must not be recorded"


@pytest.mark.asyncio
async def test_digest_is_null_when_ollama_does_not_report_one(tmp_path):
    src = _write_input(tmp_path)
    client = _FakeClient(["CORRECT"] * 3, tags={"models": []})
    assert await _rescore(src, client) == 0
    doc = json.loads(rescore.default_out_path(src, "judge-a:latest", "strict").read_text())
    assert doc["rejudge"]["judge-a:latest"]["provenance"]["digest"] is None


@pytest.mark.asyncio
async def test_resume_continues_where_it_stopped(tmp_path):
    src = _write_input(tmp_path)
    # q1 judged, then the judge fails on q3_abs: stop, keep progress, exit 1.
    first = _FakeClient(["CORRECT", "FAIL"])
    assert await _rescore(src, first) == 1
    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    partial = json.loads(out.read_text())
    assert partial["rejudge"]["judge-a:latest"]["summary"]["complete"] is False

    second = _FakeClient(["CORRECT", "INCORRECT"])
    assert await _rescore(src, second) == 0
    # only q3_abs and q4 are judged on the second run
    assert len(second.posts) == 2
    assert second.posts[0][1]["messages"][-1]["content"].startswith(
        runner.ABSTENTION_JUDGE_PROMPT.split("\n", 1)[0])
    doc = json.loads(out.read_text())
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [True, False, True, False, False]
    assert doc["rejudge"]["judge-a:latest"]["summary"]["complete"] is True

    # a third run over a complete output makes no judge calls at all
    third = _FakeClient([])
    assert await _rescore(src, third) == 0
    assert third.posts == []


@pytest.mark.asyncio
async def test_resume_refuses_a_different_source(tmp_path):
    src = _write_input(tmp_path)
    assert await _rescore(src, _FakeClient(["FAIL"])) == 1
    changed = [dict(r) for r in ROWS]
    changed[0]["answer"] = "Something else."
    _write_input(tmp_path, rows=changed)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]))
    assert exc.value.code == 2


@pytest.mark.asyncio
async def test_two_judges_get_two_files(tmp_path):
    src = _write_input(tmp_path)
    assert await _rescore(src, _FakeClient(["CORRECT"] * 3), model="qwen3:4b-instruct-2507") == 0
    assert await _rescore(src, _FakeClient(["INCORRECT"] * 3), model="llama3.1:8b") == 0
    a = rescore.default_out_path(src, "qwen3:4b-instruct-2507", "strict")
    b = rescore.default_out_path(src, "llama3.1:8b", "strict")
    assert a != b and a.exists() and b.exists()
    assert json.loads(a.read_text())["rejudge"]["qwen3:4b-instruct-2507"]["summary"]["correct"] == 3
    assert json.loads(b.read_text())["rejudge"]["llama3.1:8b"]["summary"]["correct"] == 0


@pytest.mark.asyncio
async def test_refuses_to_write_over_the_input(tmp_path):
    src = _write_input(tmp_path)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]), out=src)
    assert exc.value.code == 2


@pytest.mark.asyncio
async def test_refuses_schema_1_rows(tmp_path, capsys):
    old = [{k: v for k, v in r.items()
            if k not in ("answer", "reasoning_tokens", "schema_version")} for r in ROWS]
    src = _write_input(tmp_path, rows=old)
    client = _FakeClient([])
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, client)
    assert exc.value.code == 2
    assert "schema" in capsys.readouterr().err.lower()
    assert client.posts == []


@pytest.mark.asyncio
async def test_refuses_rows_without_question_id_or_gold(tmp_path, capsys):
    rows = [{k: v for k, v in r.items() if k not in ("question_id", "gold_answer")}
            for r in ROWS]
    src = _write_input(tmp_path, rows=rows)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]))
    assert exc.value.code == 2
    assert "gold_answer" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_official_protocol_needs_the_official_judge_module(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rescore, "OFFICIAL_JUDGE_PATH", tmp_path / "absent" / "longmemeval_official_judge.py")
    src = _write_input(tmp_path)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]), protocol="official")
    assert exc.value.code == 2
    assert "longmemeval_official_judge.py" in capsys.readouterr().err


def test_cli_parses_the_card_flags():
    a = rescore.build_parser().parse_args(
        ["r.json", "--rejudge-model", "m", "--judge-url", "http://u",
         "--judge-protocol", "official", "--out", "o.json"])
    assert (a.results, a.rejudge_model, a.judge_url, a.judge_protocol, a.out) == (
        "r.json", "m", "http://u", "official", "o.json")
    d = rescore.build_parser().parse_args(["r.json", "--rejudge-model", "m"])
    assert d.judge_protocol == "strict" and d.out is None


@pytest.mark.asyncio
async def test_resume_refuses_a_changed_judge_digest(tmp_path):
    """Verdicts from two different model builds must not share one file."""
    src = _write_input(tmp_path)
    tags_a = {"models": [{"name": "judge-a:latest", "digest": "aaa"}]}
    assert await _rescore(src, _FakeClient(["CORRECT", "FAIL"], tags=tags_a)) == 1
    tags_b = {"models": [{"name": "judge-a:latest", "digest": "bbb"}]}
    client = _FakeClient([], tags=tags_b)
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, client)
    assert exc.value.code == 2
    assert client.posts == []


@pytest.mark.asyncio
async def test_corrupt_existing_output_is_refused_with_a_hint(tmp_path, capsys):
    src = _write_input(tmp_path)
    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    out.write_text("{not json")
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, _FakeClient([]))
    assert exc.value.code == 2
    assert "--out" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_resume_keeps_the_first_run_digest(tmp_path):
    src = _write_input(tmp_path)
    tags = {"models": [{"name": "judge-a:latest", "digest": "aaa"}]}
    assert await _rescore(src, _FakeClient(["CORRECT", "FAIL"], tags=tags)) == 1
    # Ollama no longer reports a digest: allowed, the first digest is kept.
    assert await _rescore(src, _FakeClient(["CORRECT", "CORRECT"], tags={"models": []})) == 0
    doc = json.loads(rescore.default_out_path(src, "judge-a:latest", "strict").read_text())
    prov = doc["rejudge"]["judge-a:latest"]["provenance"]
    assert prov["digest"] == "aaa"
    assert prov["digest_current"] is None


def test_main_with_an_unreachable_judge_keeps_progress(tmp_path):
    """Real httpx client, nothing listening: exit 1, a partial file, input untouched."""
    src = _write_input(tmp_path)
    before = src.read_bytes()
    code = rescore.main([str(src), "--rejudge-model", "judge-a:latest",
                         "--judge-url", "http://127.0.0.1:9", "--timeout", "2"])
    assert code == 1
    assert src.read_bytes() == before
    doc = json.loads(rescore.default_out_path(src, "judge-a:latest", "strict").read_text())
    s = doc["rejudge"]["judge-a:latest"]["summary"]
    assert s["complete"] is False
    assert doc["rejudge"]["judge-a:latest"]["provenance"]["digest"] is None


@pytest.mark.asyncio
async def test_write_atomic_uses_unique_temp_file_no_alias(tmp_path):
    """Temp file must not alias the input (e.g. input run.json.tmp, out run.json)."""
    src = _write_input(tmp_path, name="run.json.tmp")
    before = src.read_bytes()
    client = _FakeClient(["CORRECT", "CORRECT", "INCORRECT"])
    out = tmp_path / "run.json"
    await _rescore(src, client, out=out)
    assert src.read_bytes() == before, "input must never be modified"
    assert out.exists()
    doc = json.loads(out.read_text())
    assert len(doc["results"]) == 5


@pytest.mark.asyncio
async def test_rescore_input_with_existing_rejudge_drops_old_verdicts(tmp_path):
    """When input is a rescore output, old rejudge records for the model are dropped."""
    src = _write_input(tmp_path)
    client = _FakeClient(["CORRECT", "CORRECT", "INCORRECT"])
    await _rescore(src, client)
    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    # Now use the output as input for a fresh rescore with same model.
    # A fresh --out is created (derived from the input file name).
    client2 = _FakeClient(["INCORRECT", "INCORRECT", "CORRECT"])
    await _rescore(out, client2, model="judge-a:latest")
    # The fresh output file is named after the input (which was the first output).
    fresh_out = rescore.default_out_path(out, "judge-a:latest", "strict")
    doc = json.loads(fresh_out.read_text())
    # All rows should have fresh verdicts from the second run.
    # q1: INCORRECT -> False; q2: gated (IDK) -> False; q3_abs: INCORRECT -> False;
    # q4: CORRECT -> True; q5: gated (answer_error) -> False.
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [False, False, False, True, False]


@pytest.mark.asyncio
async def test_row_verdicts_without_a_top_level_entry_are_rejudged(tmp_path):
    """Row verdicts for the model are dropped even when the top-level entry is gone."""
    stale = {"judge-a:latest": {"correct": True}, "other:latest": {"correct": True}}
    src = _write_input(tmp_path, rows=[dict(r, rejudge=dict(stale)) for r in ROWS])
    before = src.read_bytes()
    client = _FakeClient(["INCORRECT", "INCORRECT", "INCORRECT"])
    await _rescore(src, client)
    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    doc = json.loads(out.read_text())
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    assert got == [False, False, False, False, False]
    assert len(client.posts) == 3
    assert all(r["rejudge"]["other:latest"] == {"correct": True} for r in doc["results"])
    assert src.read_bytes() == before


def test_write_atomic_gives_the_umask_mode(tmp_path):
    import os
    old = os.umask(0o022)
    try:
        rescore._write_atomic(tmp_path / "out.json", {"a": 1})
    finally:
        os.umask(old)
    assert (tmp_path / "out.json").stat().st_mode & 0o777 == 0o644


def test_write_atomic_failure_leaves_no_temp_file(tmp_path):
    out = tmp_path / "out.json"
    out.write_text("{}")
    with pytest.raises(TypeError):
        rescore._write_atomic(out, {"a": object()})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]
    assert out.read_text() == "{}"


@pytest.mark.asyncio
async def test_judge_url_defaults_to_remote_llm_url(tmp_path, monkeypatch):
    """--judge-url defaults to runner.REMOTE_LLM_URL, read at call time (no reload)."""
    monkeypatch.setattr(runner, "REMOTE_LLM_URL", "http://custom:11434")
    src = _write_input(tmp_path)
    client = _FakeClient(["CORRECT"] * 3)
    await rescore.rescore(src, model="judge-a:latest", client=client)
    assert client.gets[0] == "http://custom:11434/api/tags"


@pytest.mark.asyncio
async def test_resume_refuses_when_saved_model_differs_after_sanitization(tmp_path, capsys):
    """Sanitized model names like a:b and a_b collide on default output; refuse on resume."""
    src = _write_input(tmp_path)
    # First run with model "a:b" -> sanitized to "a_b"
    client1 = _FakeClient(["CORRECT", "FAIL"])
    await _rescore(src, client1, model="a:b")
    # Try to resume with model "a_b" (same sanitized name) - should refuse
    client2 = _FakeClient([])
    with pytest.raises(SystemExit) as exc:
        await _rescore(src, client2, model="a_b")
    assert exc.value.code == 2
    assert "model" in capsys.readouterr().err.lower()


@pytest.mark.asyncio
async def test_resume_prefers_exact_model_key_over_sanitized(tmp_path):
    """Output holding both 'a:b' and 'a_b': resume with 'a_b' uses the 'a_b' provenance."""
    src = _write_input(tmp_path)
    out = rescore.default_out_path(src, "a_b", "strict")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    prompt_sha = {
        "judge": hashlib.sha256(runner.JUDGE_PROMPT.encode()).hexdigest(),
        "abstention": hashlib.sha256(runner.ABSTENTION_JUDGE_PROMPT.encode()).hexdigest(),
    }

    def prov(model):
        return {"model": model, "digest": None, "digest_current": None,
                "protocol": "strict", "prompt_sha256": prompt_sha,
                "source_sha256": sha, "timeout": 120.0}

    doc = {"results": [dict(r) for r in ROWS],
           "rescore_source": {"file": src.name, "sha256": sha},
           "rejudge": {"a:b": {"provenance": prov("a:b"), "summary": {}},
                       "a_b": {"provenance": prov("a_b"), "summary": {}}}}
    out.write_text(json.dumps(doc))
    client = _FakeClient(["CORRECT", "CORRECT", "INCORRECT"])
    code = await rescore.rescore(src, model="a_b", client=client, out=out)
    assert code == 0
    saved = json.loads(out.read_text())["rejudge"]
    assert saved["a_b"]["provenance"]["model"] == "a_b"


@pytest.mark.asyncio
async def test_malformed_input_exits_2_with_error_line(tmp_path, capsys):
    """Input that is not valid JSON, or whose results is not a list, exits 2
    via _die (an ERROR line), not a traceback."""
    src = tmp_path / "run.json"
    client = _FakeClient([])
    src.write_text("not json")
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(src, model="judge-a:latest", client=client)
    assert exc.value.code == 2
    assert capsys.readouterr().err.strip().startswith("ERROR:")

    src.write_text(json.dumps({"results": "not a list"}))
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(src, model="judge-a:latest", client=client)
    assert exc.value.code == 2
    assert capsys.readouterr().err.strip().startswith("ERROR:")


@pytest.mark.asyncio
async def test_official_protocol_checked_before_reading_input(tmp_path, monkeypatch, capsys):
    """Official judge module check happens before reading the input file."""
    monkeypatch.setattr(rescore, "OFFICIAL_JUDGE_PATH", tmp_path / "absent" / "longmemeval_official_judge.py")
    src = _write_input(tmp_path)
    # Make the input unreadable to prove we never try to read it
    src.chmod(0o000)
    try:
        with pytest.raises(SystemExit) as exc:
            await _rescore(src, _FakeClient([]), protocol="official")
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "longmemeval_official_judge.py" in err
    finally:
        src.chmod(0o644)


@pytest.mark.asyncio
async def test_missing_input_exits_2_with_error_line(tmp_path, capsys):
    """Missing or unreadable input exits 2 with an ERROR line."""
    missing = tmp_path / "does_not_exist.json"
    client = _FakeClient([])
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(missing, model="judge-a:latest", client=client)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.strip().startswith("ERROR:")


@pytest.mark.asyncio
@pytest.mark.parametrize("rejudge", [[], {"m": "x"}, {"m": {"provenance": "x"}}, {"m": {"other": "data"}}])
async def test_malformed_rejudge_in_existing_output_exits_2(tmp_path, capsys, rejudge):
    """A non-dict rejudge block, or a non-dict entry/provenance, exits 2 via
    _die (an ERROR line naming the file), not an AttributeError traceback."""
    src = _write_input(tmp_path)
    out = rescore.default_out_path(src, "m", "strict")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    doc = {"results": [], "rescore_source": {"file": src.name, "sha256": sha},
           "rejudge": rejudge}
    out.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(src, model="m", client=_FakeClient([]), out=out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.strip().startswith("ERROR:")
    assert out.name in err
    assert "--out" in err


@pytest.mark.asyncio
async def test_provenance_empty_dict_for_exact_key_dies(tmp_path, capsys):
    """An empty provenance {} for the exact model key must die, not skip checks."""
    src = _write_input(tmp_path)
    out = rescore.default_out_path(src, "m", "strict")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    doc = {"results": [], "rescore_source": {"file": src.name, "sha256": sha},
           "rejudge": {"m": {"provenance": {}}}}
    out.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(src, model="m", client=_FakeClient([]), out=out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.strip().startswith("ERROR:")
    assert out.name in err
    assert "malformed rejudge block" in err
    assert "--out" in err


@pytest.mark.asyncio
async def test_good_entry_followed_by_malformed_dies(tmp_path, capsys):
    """A good matching entry followed by a malformed one must die."""
    src = _write_input(tmp_path)
    out = rescore.default_out_path(src, "m", "strict")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    prompt_sha = {
        "judge": hashlib.sha256(runner.JUDGE_PROMPT.encode()).hexdigest(),
        "abstention": hashlib.sha256(runner.ABSTENTION_JUDGE_PROMPT.encode()).hexdigest(),
    }
    doc = {"results": [], "rescore_source": {"file": src.name, "sha256": sha},
           "rejudge": {"m": {"provenance": {"model": "m", "protocol": "strict", "prompt_sha256": prompt_sha, "source_sha256": sha, "digest": None, "digest_current": None, "timeout": 120.0}},
                       "m2": {"provenance": {}}}}
    out.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        await rescore.rescore(src, model="m", client=_FakeClient([]), out=out)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.strip().startswith("ERROR:")
    assert out.name in err
    assert "malformed rejudge block" in err
    assert "--out" in err


@pytest.mark.asyncio
async def test_normal_resume_still_works(tmp_path):
    """A normal resume still works after the provenance validation change."""
    src = _write_input(tmp_path)
    # First run: create output file by judging all rows
    code1 = await _rescore(src, _FakeClient(["CORRECT", "CORRECT", "INCORRECT", "CORRECT", "CORRECT"]))
    assert code1 == 0
    out = rescore.default_out_path(src, "judge-a:latest", "strict")
    # Second run: resume from existing output file
    code2 = await _rescore(src, _FakeClient(["CORRECT", "CORRECT", "INCORRECT", "CORRECT", "CORRECT"]), out=out)
    assert code2 == 0
    doc = json.loads(out.read_text())
    got = [r["rejudge"]["judge-a:latest"]["correct"] for r in doc["results"]]
    # Match the verdict pattern from the original test
    assert got == [True, False, True, False, False]
