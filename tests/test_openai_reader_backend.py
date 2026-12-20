"""``--llm-backend openai`` in the LoCoMo runner (E-059 harness).

Every HTTP call goes to a fake client: no network. The existing ollama and
llama-server payloads are pinned here so the new backend cannot move them.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from taosmd import api as taosmd_api
from taosmd.answer_context import GUIDANCE

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "locomo_runner.py"

READER_URL = "http://reader.invalid:30180"


def _load_runner():
    spec = importlib.util.spec_from_file_location("locomo_runner_openai", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _words(si, ti, n=40):
    return " ".join(f"w{si}x{ti}x{k}" for k in range(n))


def _conv(n_qa=1):
    conv = {"sample_id": "conv-1", "conversation": {"speaker_a": "Ann", "speaker_b": "Bo"}, "qa": []}
    dates = ["1:56 pm on 8 May, 2023", "9:00 am on 20 May, 2023"]
    for si, dt in enumerate(dates, start=1):
        conv["conversation"][f"session_{si}_date_time"] = dt
        conv["conversation"][f"session_{si}"] = [
            {"speaker": "Ann" if t % 2 == 0 else "Bo", "dia_id": f"D{si}:{t + 1}",
             "text": _words(si, t)}
            for t in range(4)
        ]
    conv["qa"] = [{"question": f"What breed is Rex {i}?", "answer": "beagle", "category": 1,
                   "evidence": ["D1:3"]} for i in range(n_qa)]
    return conv


ENV = {"recipe": "r1", "embedder": "fake-embed", "reranker": None, "reranker_available": True,
       "fusion": "boost", "strategy": "thorough", "candidate_top_k": None}


def _openai_body(content="beagle", *, finish="stop", usage=True, details=True, reasoning_content=None):
    msg = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    body = {"choices": [{"message": msg, "finish_reason": finish}]}
    if usage:
        body["usage"] = {"prompt_tokens": 900, "completion_tokens": 40}
        if details:
            body["usage"]["completion_tokens_details"] = {"reasoning_tokens": 30}
    return body


class _Resp:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _Client:
    calls: list = []
    bodies: list = []

    def __init__(self, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aclose(self):
        pass

    async def post(self, url, json=None, headers=None, **kw):
        _Client.calls.append({"url": url, "json": json, "headers": headers})
        if url.endswith("/v1/chat/completions") and "reader.invalid" in url:
            body = _Client.bodies.pop(0) if _Client.bodies else _openai_body()
            return _Resp(body)
        if url.endswith("/v1/chat/completions"):
            return _Resp({"choices": [{"message": {"content": "beagle"}}]})
        return _Resp({"response": "beagle"})


@pytest.fixture
def mod(monkeypatch):
    for var in ("TAOSMD_CONTEXT_MODE", "TAOSMD_PRODUCT_CONFIG", "E059_TEST_KEY"):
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
    monkeypatch.setattr(m.httpx, "AsyncClient", _Client)
    _Client.calls = []
    _Client.bodies = []
    return m


OPENAI = ["--llm-backend", "openai", "--llm-server-url", READER_URL, "--model", "qwen4"]


def _run(mod, tmp_path, extra=(), n_qa=1, inline_judge=False):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv(n_qa)]))
    out = tmp_path / "out.json"
    argv = ["--dataset", str(ds), "--conversations", "1", "--out", str(out),
            "--context", "product", "--reader-ctx-tokens", "100000", "--answer-limit", "24",
            "--concurrency", "1", *extra]
    if not inline_judge:
        argv.append("--no-inline-judge")
    args = mod._build_parser().parse_args(argv)
    rc = asyncio.run(mod.run(args))
    return rc, out


def _reader_calls():
    return [c for c in _Client.calls if "reader.invalid" in c["url"]]


# -- 1. the request ---------------------------------------------------------

def test_openai_posts_chat_completions_with_model_messages_temperature_and_options(mod, tmp_path):
    rc, out = _run(mod, tmp_path, [*OPENAI, "--reasoning-effort", "low", "--max-tokens", "8192",
                                   "--gen-temp", "1.0"])
    assert rc == 0
    calls = _reader_calls()
    assert len(calls) == 1
    assert calls[0]["url"] == READER_URL + "/v1/chat/completions"
    p = calls[0]["json"]
    assert p["model"] == "qwen4"
    assert p["temperature"] == 1.0
    assert p["max_tokens"] == 8192
    assert p["reasoning_effort"] == "low"
    assert [m["role"] for m in p["messages"]] == ["user"]
    assert p["messages"][0]["content"].startswith(GUIDANCE)
    assert p["messages"][0]["content"].rstrip().endswith("Answer:")


def test_openai_omits_reasoning_effort_and_max_tokens_when_unset_but_always_sends_temperature(mod, tmp_path):
    _run(mod, tmp_path, OPENAI)
    p = _reader_calls()[0]["json"]
    assert "reasoning_effort" not in p
    assert "max_tokens" not in p
    assert p["temperature"] == 0.2  # the --gen-temp default, sent explicitly


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_every_reasoning_effort_level_is_sent_verbatim(mod, tmp_path, effort):
    _run(mod, tmp_path, [*OPENAI, "--reasoning-effort", effort])
    assert _reader_calls()[0]["json"]["reasoning_effort"] == effort


def test_reasoning_effort_outside_the_set_is_rejected(mod):
    with pytest.raises(SystemExit):
        mod._build_parser().parse_args([*OPENAI, "--reasoning-effort", "medium"])


def test_bearer_token_comes_only_from_the_named_env_var(mod, tmp_path, monkeypatch):
    monkeypatch.setenv("E059_TEST_KEY", "sk-test-not-real")
    _run(mod, tmp_path, [*OPENAI, "--api-key-env", "E059_TEST_KEY"])
    assert _reader_calls()[0]["headers"] == {"Authorization": "Bearer sk-test-not-real"}
    assert "sk-test-not-real" not in (tmp_path / "out.json").read_text()


def test_no_bearer_header_without_api_key_env(mod, tmp_path):
    _run(mod, tmp_path, OPENAI)
    assert not _reader_calls()[0]["headers"]


def test_a_token_on_argv_is_not_accepted_or_echoed(mod, capsys):
    for argv in (["--api-key", "sk-test-not-real"], ["--api-key=sk-test-not-real"]):
        with pytest.raises(SystemExit):
            mod._build_parser().parse_args([*OPENAI, *argv])
        assert "sk-test-not-real" not in capsys.readouterr().err


def test_a_value_passed_as_the_env_var_name_is_not_echoed(mod, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, [*OPENAI, "--api-key-env", "sk-test/not+real"])
    assert exc.value.code == 2
    assert "sk-test/not+real" not in capsys.readouterr().err


def test_api_key_env_naming_an_unset_variable_is_refused(mod, tmp_path):
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, [*OPENAI, "--api-key-env", "E059_TEST_KEY"])
    assert exc.value.code == 2


# -- 2. system prefix --------------------------------------------------------

def test_system_prefix_file_is_the_first_message_byte_for_byte(mod, tmp_path):
    prefix = "You are the taOS reader.\nKeep answers short.\n"
    pf = tmp_path / "prefix.txt"
    pf.write_bytes(prefix.encode())
    _run(mod, tmp_path, [*OPENAI, "--system-prefix-file", str(pf)])
    msgs = _reader_calls()[0]["json"]["messages"]
    assert msgs[0] == {"role": "system", "content": prefix}
    assert msgs[1]["role"] == "user" and msgs[1]["content"].startswith(GUIDANCE)
    doc = json.loads((tmp_path / "out.json").read_text())
    assert doc["meta"]["reader_provenance"]["system_prefix_sha256"] == hashlib.sha256(prefix.encode()).hexdigest()


# -- 3 / 5 / 9. provenance and per-request accounting ------------------------

def test_provenance_redacts_the_host_and_records_the_run(mod, tmp_path):
    rc, out = _run(mod, tmp_path, [*OPENAI, "--reasoning-effort", "high", "--max-tokens", "16384",
                                   "--endpoint-label", "bench-gw", "--taostask-ref", "job-42/lease-7",
                                   "--gen-temp", "0.7"])
    text = out.read_text()
    assert "reader.invalid" not in text, "the endpoint host must never reach the results file"
    prov = json.loads(text)["meta"]["reader_provenance"]
    assert prov == {
        "backend": "openai",
        "endpoint": "http://bench-gw:30180",
        "model": "qwen4",
        "reasoning_effort": "high",
        "temperature": 0.7,
        "max_tokens": 16384,
        "system_prefix_sha256": None,
        "guidance_as_system": False,
        "taostask_ref": "job-42/lease-7",
    }


def test_endpoint_without_a_label_is_still_redacted(mod, tmp_path):
    _, out = _run(mod, tmp_path, OPENAI)
    text = out.read_text()
    assert "reader.invalid" not in text
    assert json.loads(text)["meta"]["reader_provenance"]["endpoint"] == "http://redacted:30180"


def test_per_request_usage_finish_reason_and_token_split(mod, tmp_path):
    _Client.bodies = [_openai_body("beagle", reasoning_content="thinking about dogs")]
    _, out = _run(mod, tmp_path, OPENAI)
    row = json.loads(out.read_text())["results"][0]
    assert row["reader"].pop("wall_ms") >= 0
    assert row["reader"] == {
        "finish_reason": "stop",
        "prompt_tokens": 900, "cached_tokens": None,
        "completion_tokens": 40,
        "reasoning_tokens": 30,
        "reasoning_tokens_source": "usage",
        "answer_tokens": 10,
        "queue_wait_ms": None,
        "upstream_ms": None,
        "job_id": None,
    }


def test_reasoning_count_falls_back_to_reasoning_content_length(mod, tmp_path):
    _Client.bodies = [_openai_body("beagle", details=False, reasoning_content="abcd")]
    _, out = _run(mod, tmp_path, OPENAI)
    r = json.loads(out.read_text())["results"][0]["reader"]
    assert r["reasoning_tokens"] == 4
    assert r["reasoning_tokens_source"] == "reasoning_content_chars"
    assert r["answer_tokens"] is None  # cannot split tokens from a character count


def test_no_usage_block_leaves_counts_empty(mod, tmp_path):
    _Client.bodies = [_openai_body("beagle", usage=False)]
    _, out = _run(mod, tmp_path, OPENAI)
    r = json.loads(out.read_text())["results"][0]["reader"]
    assert r["prompt_tokens"] is None and r["completion_tokens"] is None
    assert r["reasoning_tokens"] is None and r["reasoning_tokens_source"] is None


def test_summary_reports_empty_answer_and_length_rates(mod, tmp_path):
    _Client.bodies = [
        _openai_body("beagle"),
        _openai_body("", finish="length"),
        _openai_body("a beagle", finish="length"),
        _openai_body("   "),
    ]
    _, out = _run(mod, tmp_path, OPENAI, n_qa=4)
    summ = json.loads(out.read_text())["meta"]["reader_summary"]
    assert summ["requests"] == 4
    assert summ["empty_answer_rate"] == 0.5
    assert summ["finish_reason_length_rate"] == 0.5


# -- 10. only the answer content is scored ----------------------------------

def test_reasoning_content_never_becomes_the_prediction(mod, tmp_path):
    _Client.bodies = [_openai_body("", finish="length", reasoning_content="the answer is beagle")]
    _, out = _run(mod, tmp_path, OPENAI)
    row = json.loads(out.read_text())["results"][0]
    assert row["predicted"] == ""
    assert "the answer is" not in json.dumps(row)


def test_openai_backend_refuses_the_inline_judge(mod, tmp_path):
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, OPENAI, inline_judge=True)
    assert exc.value.code == 2
    assert not _reader_calls()


# -- 6. guidance as a system message ----------------------------------------

def test_guidance_as_system_on_openai(mod, tmp_path):
    _run(mod, tmp_path, [*OPENAI, "--guidance-as-system"])
    msgs = _reader_calls()[0]["json"]["messages"]
    assert msgs[0] == {"role": "system", "content": GUIDANCE}
    assert msgs[1]["role"] == "user"
    assert not msgs[1]["content"].startswith(GUIDANCE)
    assert "Question: What breed is Rex 0?" in msgs[1]["content"]
    assert msgs[1]["content"].rstrip().endswith("Answer:")


def test_guidance_as_system_with_a_prefix_file_keeps_the_prefix_first(mod, tmp_path):
    pf = tmp_path / "prefix.txt"
    pf.write_text("PREFIX\n\n")
    _run(mod, tmp_path, [*OPENAI, "--guidance-as-system", "--system-prefix-file", str(pf)])
    msgs = _reader_calls()[0]["json"]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == "PREFIX\n\n" + GUIDANCE


def test_guidance_as_system_on_ollama_uses_the_system_field(mod, tmp_path):
    _run(mod, tmp_path, ["--guidance-as-system"])
    p = [c for c in _Client.calls if c["url"].endswith("/api/generate")][0]["json"]
    assert p["system"] == GUIDANCE
    assert not p["prompt"].startswith(GUIDANCE)
    assert "Question: What breed is Rex 0?" in p["prompt"]


def test_guidance_as_system_on_llama_server(mod, tmp_path):
    _run(mod, tmp_path, ["--llm-backend", "llama-server", "--guidance-as-system"])
    p = [c for c in _Client.calls if c["url"].endswith("/v1/chat/completions")][0]["json"]
    assert p["messages"][0] == {"role": "system", "content": GUIDANCE}
    assert p["messages"][1]["role"] == "user"


def test_guidance_as_system_is_recorded_and_hashed(mod, tmp_path):
    _, out = _run(mod, tmp_path, ["--guidance-as-system"])
    assert json.loads(out.read_text())["meta"]["guidance_as_system"] is True


# -- HARD RULE: existing payloads are byte-identical -------------------------

def _product_prompt_payloads(mod, tmp_path, extra=()):
    _run(mod, tmp_path, list(extra))
    return [c for c in _Client.calls if not c["url"].endswith("/api/embed")]


def test_default_ollama_product_payload_is_unchanged(mod, tmp_path):
    _, out = _run(mod, tmp_path)
    call = [c for c in _Client.calls if c["url"].endswith("/api/generate")][0]
    p = call["json"]
    assert list(p) == ["model", "prompt", "stream", "options", "think", "truncate"]
    assert p["model"] == "qwen3:4b" and p["stream"] is False and p["think"] is False
    assert p["options"] == {"temperature": 0.2, "num_ctx": 115000, "num_predict": 100}
    assert p["prompt"].startswith(GUIDANCE)
    assert not call["headers"]
    meta = json.loads(out.read_text())["meta"]
    for key in ("reader_provenance", "reader_summary", "guidance_as_system", "taostask_ref"):
        assert key not in meta
    assert "reader" not in json.loads(out.read_text())["results"][0]


def test_openai_product_run_does_not_claim_an_overflow_check(mod, tmp_path):
    _, out = _run(mod, tmp_path, OPENAI)
    doc = json.loads(out.read_text())
    assert doc["meta"]["overflow_count"] is None and doc["meta"]["reader_num_ctx"] is None
    assert doc["results"][0]["overflow"] is None
    sent = [c for c in _Client.calls if c["url"].endswith("/v1/chat/completions")][0]["json"]
    assert "truncate" not in sent


def test_default_llama_server_product_payload_is_unchanged(mod, tmp_path):
    _run(mod, tmp_path, ["--llm-backend", "llama-server"])
    call = [c for c in _Client.calls if c["url"].endswith("/v1/chat/completions")][0]
    p = call["json"]
    assert call["url"] == "http://localhost:8085/v1/chat/completions"
    assert list(p) == ["model", "messages", "temperature", "stream", "max_tokens"]
    assert [m["role"] for m in p["messages"]] == ["user"]
    assert p["temperature"] == 0.2 and p["stream"] is False
    assert not call["headers"]


def test_ollama_generate_payload_bytes_pinned(mod):
    seen = []

    class C:
        async def post(self, url, json=None, **kw):
            seen.append((url, kw, json))
            return _Resp({"response": " ok "})

    out = asyncio.run(mod._ollama_generate(C(), "http://o.invalid", "m", "P", temperature=0.2))
    assert out == "ok"
    url, kw, payload = seen[0]
    assert url == "http://o.invalid/api/generate" and kw == {}
    assert json.dumps(payload) == (
        '{"model": "m", "prompt": "P", "stream": false, "options": {"temperature": 0.2}, "think": false}'
    )


def test_llama_server_payload_bytes_pinned(mod):
    seen = []

    class C:
        async def post(self, url, json=None, **kw):
            seen.append((url, kw, json))
            return _Resp({"choices": [{"message": {"content": " ok "}}]})

    out = asyncio.run(mod._llama_server_generate(C(), "http://l.invalid", "m", "P", temperature=0.2,
                                                 num_predict=64))
    assert out == "ok"
    url, kw, payload = seen[0]
    assert url == "http://l.invalid/v1/chat/completions" and kw == {}
    assert json.dumps(payload) == (
        '{"model": "m", "messages": [{"role": "user", "content": "P"}], "temperature": 0.2, '
        '"stream": false, "max_tokens": 64}'
    )


def test_judge_request_is_unchanged_and_never_carries_reader_options(mod):
    seen = []

    class C:
        async def post(self, url, json=None, **kw):
            seen.append(json)
            return _Resp({"response": "YES"})

    v = asyncio.run(mod._judge(C(), "http://o.invalid", "m", "q", "r", "p"))
    assert v == 1.0
    assert list(seen[0]) == ["model", "prompt", "stream", "options", "think"]
    assert "system" not in seen[0]


# -- refusals ----------------------------------------------------------------

@pytest.mark.parametrize("extra", [
    ["--reasoning-effort", "low"],
    ["--max-tokens", "512"],
    ["--api-key-env", "E059_TEST_KEY"],
    ["--endpoint-label", "x"],
])
def test_openai_only_flags_are_refused_on_other_backends(mod, tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, extra)
    assert exc.value.code == 2


def test_system_prefix_file_is_refused_on_other_backends(mod, tmp_path):
    pf = tmp_path / "p.txt"
    pf.write_text("x")
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, ["--system-prefix-file", str(pf)])
    assert exc.value.code == 2


@pytest.mark.parametrize("extra", [
    ["--num-predict", "64"],
    ["--repeat-penalty", "1.1"],
    ["--stop", "x"],
    ["--no-think-prefix"],
    ["--force-empty-think"],
    ["--thinking-mode"],
])
def test_openai_refuses_levers_it_would_ignore(mod, tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, [*OPENAI, *extra])
    assert exc.value.code == 2


def test_openai_and_guidance_as_system_need_product_mode(mod, tmp_path):
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([_conv()]))
    for extra in (OPENAI, ["--guidance-as-system"]):
        args = mod._build_parser().parse_args(["--dataset", str(ds), "--no-inline-judge", *extra])
        with pytest.raises(SystemExit) as exc:
            asyncio.run(mod.run(args))
        assert exc.value.code == 2


def test_a_sidecar_from_another_reasoning_level_does_not_resume(mod, tmp_path):
    """Two reasoning levels must never resume into one sidecar."""
    flag = tmp_path / "PAUSE"
    flag.write_text("")
    common = [*OPENAI, "--pause-flag", str(flag)]
    rc, _ = _run(mod, tmp_path, [*common, "--reasoning-effort", "off", "--ckpt"])
    assert rc == 3  # paused before the first conversation, header written
    rc, _ = _run(mod, tmp_path, [*common, "--reasoning-effort", "off", "--resume"])
    assert rc == 3  # same config: resumes (and pauses again)
    rc, _ = _run(mod, tmp_path, [*common, "--reasoning-effort", "low", "--resume"])
    assert rc == 2  # config hash differs: refused


def test_taostask_ref_is_recorded_on_any_backend(mod, tmp_path):
    _, out = _run(mod, tmp_path, ["--taostask-ref", "lease-9"])
    assert json.loads(out.read_text())["meta"]["taostask_ref"] == "lease-9"


def test_openai_reader_module_parse_is_shared_with_llama_server(mod):
    from benchmarks import openai_reader
    content, meta = openai_reader.parse_chat_response({"choices": []})
    assert content == "" and meta["finish_reason"] is None


def test_reader_http_errors_never_carry_the_endpoint_host():
    import httpx

    from benchmarks import openai_reader

    class C:
        async def post(self, url, json=None, **kw):
            req = httpx.Request("POST", url)
            return httpx.Response(401, request=req)

    reader = openai_reader.ReaderConfig(
        base_url=READER_URL, model="qwen4", temperature=0.0, max_tokens=None,
        reasoning_effort=None, api_key_env=None, system_prefix_file=None,
        endpoint_label="bench-gw", guidance_as_system=False, taostask_ref=None)
    with pytest.raises(openai_reader.ReaderRequestError) as exc:
        asyncio.run(reader.answer(C(), "q"))
    msg = str(exc.value)
    assert "reader.invalid" not in msg and "401" in msg and "bench-gw" in msg
    assert "reader.invalid" not in repr(exc.value)


def test_a_new_lease_id_still_resumes_the_same_run(mod, tmp_path):
    flag = tmp_path / "PAUSE"
    flag.write_text("")
    common = [*OPENAI, "--pause-flag", str(flag)]
    rc, _ = _run(mod, tmp_path, [*common, "--taostask-ref", "lease-1", "--ckpt"])
    assert rc == 3
    rc, _ = _run(mod, tmp_path, [*common, "--taostask-ref", "lease-2", "--resume"])
    assert rc == 3  # resumed (and paused again), not refused


class _HeaderResp(_Resp):
    def __init__(self, payload, headers):
        super().__init__(payload)
        self.headers = headers


def test_gateway_timing_headers_are_recorded_and_summarised(mod, tmp_path, monkeypatch):
    import httpx

    headers = [
        httpx.Headers({"X-Taos-Queue-Wait-Ms": "250", "X-Taos-Upstream-Ms": "1000",
                       "X-Taos-Job-Id": "job-a"}),
        httpx.Headers({"x-taos-queue-wait-ms": "50", "x-taos-upstream-ms": "3000",
                       "x-taos-job-id": "job-b"}),
        httpx.Headers({}),  # absent: nulls, no error
    ]
    orig = _Client.post

    async def post(self, url, json=None, headers=None, **kw):
        resp = await orig(self, url, json=json, headers=headers, **kw)
        if "reader.invalid" in url:
            return _HeaderResp(resp.json(), hdrs.pop(0))
        return resp

    hdrs = list(headers)
    monkeypatch.setattr(_Client, "post", post)
    _, out = _run(mod, tmp_path, OPENAI, n_qa=3)
    doc = json.loads(out.read_text())
    got = [(r["reader"]["queue_wait_ms"], r["reader"]["upstream_ms"], r["reader"]["job_id"])
           for r in doc["results"]]
    assert sorted(got, key=str) == sorted([(250.0, 1000.0, "job-a"), (50.0, 3000.0, "job-b"),
                                           (None, None, None)], key=str)
    summ = doc["meta"]["reader_summary"]
    assert summ["upstream_ms_n"] == 2
    assert summ["upstream_ms_p50"] == 2000.0
    assert summ["upstream_ms_p95"] == 2900.0
    assert summ["wall_ms_p50"] >= 0 and summ["wall_ms_p95"] >= summ["wall_ms_p50"]


def test_a_malformed_timing_header_is_recorded_as_null():
    import httpx

    from benchmarks import openai_reader
    meta = openai_reader.gateway_headers(httpx.Headers({"X-Taos-Upstream-Ms": "fast",
                                                        "X-Taos-Job-Id": "j1"}))
    assert meta == {"queue_wait_ms": None, "upstream_ms": None, "job_id": "j1"}
    assert openai_reader.gateway_headers(None) == {"queue_wait_ms": None, "upstream_ms": None,
                                                   "job_id": None}


def test_a_failed_reader_request_is_counted_and_the_run_continues(mod, tmp_path, capsys):
    import httpx

    orig = _Client.post
    state = {"n": 0}

    async def post(self, url, json=None, headers=None, **kw):
        if "reader.invalid" in url:
            state["n"] += 1
            if state["n"] == 1:
                return httpx.Response(500, request=httpx.Request("POST", url))
        return await orig(self, url, json=json, headers=headers, **kw)

    _Client.post = post
    try:
        rc, out = _run(mod, tmp_path, OPENAI, n_qa=2)
    finally:
        _Client.post = orig
    doc = json.loads(out.read_text())
    assert rc == 0
    assert doc["meta"]["failed_qa"] == 1
    assert len(doc["results"]) == 1
    assert doc["meta"]["reader_summary"]["requests"] == 1
    assert "reader.invalid" not in capsys.readouterr().out


@pytest.mark.parametrize("drop", ["--llm-server-url", "--model"])
def test_openai_needs_an_explicit_server_url_and_model(mod, tmp_path, drop):
    argv = list(OPENAI)
    i = argv.index(drop)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        _run(mod, tmp_path, argv)
    assert exc.value.code == 2
    assert not _Client.calls


def test_explicit_default_looking_values_are_accepted(mod, tmp_path):
    rc, _ = _run(mod, tmp_path, ["--llm-backend", "openai", "--llm-server-url",
                                 "http://localhost:8085", "--model", "qwen3:4b"])
    assert rc == 0


def test_default_url_and_model_values_are_unchanged(mod):
    args = mod._build_parser().parse_args([])
    assert args.llm_server_url == "http://localhost:8085" and args.model == "qwen3:4b"
    assert json.dumps({"u": args.llm_server_url}) == '{"u": "http://localhost:8085"}'
