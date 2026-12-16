"""``--context product`` in the LoCoMo runner."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from taosmd import api as taosmd_api

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "locomo_runner.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("locomo_runner_product", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _words(si, ti, n=240):
    return " ".join(f"w{si}x{ti}x{k}" for k in range(n))


def _conv():
    conv = {"sample_id": "conv-1", "conversation": {"speaker_a": "Ann", "speaker_b": "Bo"}, "qa": []}
    dates = ["1:56 pm on 8 May, 2023", "9:00 am on 20 May, 2023", "6:30 pm on 1 June, 2023"]
    for si, dt in enumerate(dates, start=1):
        conv["conversation"][f"session_{si}_date_time"] = dt
        conv["conversation"][f"session_{si}"] = [
            {"speaker": "Ann" if t % 2 == 0 else "Bo", "dia_id": f"D{si}:{t + 1}",
             "text": _words(si, t)}
            for t in range(8)
        ]
    conv["qa"] = [{"question": "What breed is Rex?", "answer": "beagle", "category": 1,
                   "evidence": ["D1:3", "D3:2"]}]
    return conv


ENV = {"recipe": "r1", "embedder": "fake-embed", "reranker": None, "reranker_available": True,
       "fusion": "boost", "strategy": "thorough", "candidate_top_k": None}


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    status_code = 200


class _Client:
    posts: list = []

    def __init__(self, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aclose(self):
        pass

    async def post(self, url, json=None, **kw):
        _Client.posts.append({"url": url, "json": json})
        # Handle token counting endpoints
        if "/api/tokenize" in url or "/api/generate" in url:
            # Return a realistic token count for the prompt
            return _Resp({"response": "", "prompt_eval_count": 5000})
        return _Resp({"response": "beagle"})


@pytest.fixture
def mod(monkeypatch):
    for var in ("TAOSMD_CONTEXT_MODE", "TAOSMD_PRODUCT_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    m = _load_runner()
    orig = taosmd_api._ensure_stores

    async def ensure(data_dir=None):
        stores = await orig(data_dir)

        async def fake_embed(text, task="search_document"):
            h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
            return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

        stores["vector"].embed = fake_embed
        return stores

    async def env(data_dir, agent="bench_eval"):
        return dict(ENV)

    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    monkeypatch.setattr(taosmd_api, "_ensure_stores", ensure)
    monkeypatch.setattr(m, "product_environment", env)
    _Client.posts = []
    return m


def _run(mod, monkeypatch, tmp_path, extra=()):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    monkeypatch.setattr(mod.httpx, "AsyncClient", _Client)
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out),
        "--context", "product", "--reader-ctx-tokens", "100000", "--answer-limit", "24",
        "--concurrency", "1", *extra])
    rc = asyncio.run(mod.run(args))
    return rc, json.loads(out.read_text())


def test_product_run_no_char_cut_guidance_and_records(mod, monkeypatch, tmp_path):
    rc, doc = _run(mod, monkeypatch, tmp_path)
    assert rc == 0
    # Find the generation call (skip token counting calls which use num_predict: 0)
    gen_post = next(p for p in _Client.posts if "/api/generate" in p["url"] and p["json"].get("options", {}).get("num_predict") == 100)
    prompt = gen_post["json"]["prompt"]
    from taosmd.answer_context import GUIDANCE
    assert prompt.startswith(GUIDANCE)
    assert len(prompt) > 16_000
    assert gen_post["json"]["options"]["num_ctx"] == 100_000 + 15000
    row = doc["results"][0]
    ctx = prompt[len(GUIDANCE) + 2: prompt.index("\n\nQuestion:")]
    assert row["product"]["context_sha256"] == hashlib.sha256(ctx.encode()).hexdigest()
    assert row["product"]["sessions_dropped"] == 0
    assert row["product"]["tokens_used"] > 0
    # sessions are dated from the LoCoMo timestamps, oldest first, speaker as role
    assert "Session 2023-05-08 (Mon)" in ctx
    # The context starts with "Current date: ..." then sessions in chronological order
    session_1_idx = ctx.index("Session 2023-05-08 (Mon)")
    session_2_idx = ctx.index("Session 2023-05-20")
    session_3_idx = ctx.index("Session 2023-06-01")
    assert session_1_idx < session_2_idx < session_3_idx
    assert "Ann: w1x0x0" in ctx
    assert "Current date: 2023-06-01 (Thu)" in ctx
    # both evidence turns reached the reader, and the report says so
    assert row["evidence_hits"] == 2 and row["evidence_dropped"] == 0
    assert [b["session_id"] for b in row["product"]["included"]] == ["session_1", "session_2", "session_3"]
    assert row["product"]["included"][0]["span"] == "whole"
    assert row["product"]["dropped"] == []
    assert doc["meta"]["context_mode"] == "product"
    assert doc["meta"]["reader_ctx_tokens"] == 100_000


def test_product_evidence_trimmed_is_reported_under_a_small_budget(mod, monkeypatch, tmp_path):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    monkeypatch.setattr(mod.httpx, "AsyncClient", _Client)
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge",
        "--out", str(tmp_path / "o.json"), "--context", "product",
        "--reader-ctx-tokens", "6000", "--answer-limit", "24", "--concurrency", "1"])
    asyncio.run(mod.run(args))
    row = json.loads((tmp_path / "o.json").read_text())["results"][0]
    p = row["product"]
    assert (p["sessions_included"], p["sessions_trimmed"], p["sessions_dropped"]) == (3, 2, 0)
    assert p["sessions_included"] + p["sessions_dropped"] == 3
    assert row["product"]["tokens_used"] > 0
    assert row["evidence_hits"] + row["evidence_dropped"] == 2
    assert row["evidence_dropped"] >= 1


def test_product_mode_requires_reader_ctx_tokens(mod, tmp_path, capsys):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    args = mod._build_parser().parse_args(["--dataset", str(ds), "--context", "product"])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(mod.run(args))
    assert exc.value.code == 2
    assert "--reader-ctx-tokens" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--cove", "--full-context", "--hyde", "--few-shot", "--llm-rerank",
                                  "--emem-edu", "--timeline-format", "--empty-retry"])
def test_product_mode_refuses_levers_it_would_ignore(mod, tmp_path, flag):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--context", "product", "--reader-ctx-tokens", "1000", flag])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(mod.run(args))
    assert exc.value.code == 2


def test_unreadable_session_date_is_refused(mod):
    with pytest.raises(ValueError):
        mod._locomo_session_date("session_1", "sometime in spring")


def test_legacy_default_is_unchanged(mod, monkeypatch):
    args = mod._build_parser().parse_args([])
    assert args.context is None and mod.resolve_context_mode(args) == "legacy"


def test_environment_is_recorded(mod, monkeypatch, tmp_path):
    rc, doc = _run(mod, monkeypatch, tmp_path)
    assert doc["meta"]["product_environment"]["embedder"] == "fake-embed"


def test_degraded_ingest_stops_the_run(mod, monkeypatch, tmp_path):
    orig = taosmd_api.ingest

    async def degraded(*a, **k):
        return {**(await orig(*a, **k)), "degraded": True, "vector_failures": 2}

    monkeypatch.setattr(taosmd_api, "ingest", degraded)
    with pytest.raises(RuntimeError, match="not embedded"):
        _run(mod, monkeypatch, tmp_path)


def test_missing_reranker_stops_the_run(mod, monkeypatch, tmp_path):
    async def env(data_dir, agent="bench_eval"):
        return {**ENV, "reranker": "bge-v2-m3", "reranker_available": False}

    monkeypatch.setattr(mod, "product_environment", env)
    with pytest.raises(SystemExit) as exc:
        _run(mod, monkeypatch, tmp_path)
    assert exc.value.code == 1


def test_overflow_prompt_is_recorded_and_reader_not_called(mod, monkeypatch, tmp_path):
    """A prompt exceeding num_ctx is recorded as overflow and the reader is not called."""
    class OverflowResp(_Resp):
        def json(self):
            return {"response": "", "prompt_eval_count": 120_000}

    class OverflowClient(_Client):
        async def post(self, url, json=None, **kw):
            self.posts.append({"url": url, "json": json})
            if "/api/tokenize" in url or "/api/generate" in url:
                # Return a token count that exceeds the window (120_000 > 110_000)
                return OverflowResp("")
            return _Resp({"response": "beagle"})

    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    monkeypatch.setattr(mod.httpx, "AsyncClient", OverflowClient)
    # reader_ctx_tokens=100_000, margin=15000, effective_num_ctx=115_000
    # But we set reader_num_ctx=110_000 to force overflow
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out),
        "--context", "product", "--reader-ctx-tokens", "100000", "--reader-num-ctx", "110000",
        "--answer-limit", "24", "--concurrency", "1"])
    rc = asyncio.run(mod.run(args))
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["meta"]["overflow_count"] == 1
    assert doc["meta"]["max_prompt_tokens"] == 120_000
    row = doc["results"][0]
    assert row["overflow"] is True
    assert row["prompt_tokens"] == 120_000
    assert row["predicted"] == ""


def test_reader_num_ctx_refuses_too_small_window(mod, tmp_path):
    """--reader-num-ctx smaller than --reader-ctx-tokens refuses to start."""
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--context", "product",
        "--reader-ctx-tokens", "100000", "--reader-num-ctx", "50000",
        "--out", str(out)])
    rc = asyncio.run(mod.run(args))
    assert rc == 2


def test_margin_grows_with_budget_when_reader_num_ctx_absent(mod, monkeypatch, tmp_path):
    """The margin grows with the budget when --reader-num-ctx is absent."""
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    monkeypatch.setattr(mod.httpx, "AsyncClient", _Client)

    # With reader_ctx_tokens=100_000, margin should be ceil(0.15 * 100_000) = 15000
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out),
        "--context", "product", "--reader-ctx-tokens", "100000", "--answer-limit", "24",
        "--concurrency", "1"])
    rc = asyncio.run(mod.run(args))
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["meta"]["reader_overhead_tokens"] == 15000
    assert doc["meta"]["effective_num_ctx"] == 115_000

    # With reader_ctx_tokens=10_000, margin should be max(1536, ceil(0.15 * 10_000)) = 1536
    out2 = tmp_path / "out2.json"
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out2),
        "--context", "product", "--reader-ctx-tokens", "10000", "--answer-limit", "24",
        "--concurrency", "1"])
    rc = asyncio.run(mod.run(args))
    assert rc == 0
    doc = json.loads(out2.read_text())
    assert doc["meta"]["reader_overhead_tokens"] == 1536
    assert doc["meta"]["effective_num_ctx"] == 11_536


def test_locomo_rows_carry_prompt_tokens_and_num_predict(mod, monkeypatch, tmp_path):
    """LoCoMo rows carry prompt_tokens and the request carries num_predict."""
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    out = tmp_path / "out.json"
    monkeypatch.setattr(mod.httpx, "AsyncClient", _Client)
    args = mod._build_parser().parse_args([
        "--dataset", str(ds), "--conversations", "1", "--no-inline-judge", "--out", str(out),
        "--context", "product", "--reader-ctx-tokens", "100000", "--answer-limit", "24",
        "--concurrency", "1"])
    rc = asyncio.run(mod.run(args))
    assert rc == 0
    doc = json.loads(out.read_text())
    row = doc["results"][0]
    assert "prompt_tokens" in row
    assert row["prompt_tokens"] > 0
    # Find the generation call and verify num_predict=100
    gen_post = next(p for p in _Client.posts
                    if "/api/generate" in p["url"]
                    and p["json"].get("options", {}).get("num_predict") == 100)
    assert gen_post["json"]["options"]["num_predict"] == 100
