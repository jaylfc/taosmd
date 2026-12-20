"""``--llm-backend openai`` in the LongMemEval runner's product-mode reader (E-059).

Fake HTTP client only. The judge stays on the Ollama judge path, and the
default reader payload is pinned so the new backend cannot move it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from taosmd import api as taosmd_api
from taosmd.answer_context import GUIDANCE

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_PATH = REPO_ROOT / "benchmarks" / "longmemeval_runner.py"
READER_URL = "http://reader.invalid:30180"


def _load_runner():
    spec = importlib.util.spec_from_file_location("longmemeval_runner_openai", RUNNER_PATH)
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


def _openai_body(content="Rex is a beagle", finish="stop", reasoning_content=None):
    msg = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 50,
                      "completion_tokens_details": {"reasoning_tokens": 44}}}


class _Client:
    def __init__(self, bodies=None):
        self.calls = []
        self.bodies = list(bodies or [])

    async def post(self, url, json=None, timeout=30, headers=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if url.endswith("/v1/chat/completions"):
            return _Resp(self.bodies.pop(0) if self.bodies else _openai_body())
        if json and json.get("options", {}).get("num_predict") == 16:  # the judge
            return _Resp({"message": {"content": "CORRECT"}})
        return _Resp({"message": {"content": "Rex is a beagle"}, "prompt_eval_count": 4321})

    async def aclose(self):
        pass


def _words(si, ti, n=40):
    return " ".join(f"w{si}x{ti}x{k}" for k in range(n))


def _item():
    return {
        "question_id": "q1",
        "question": "What breed is Rex?",
        "question_type": "temporal",
        "answer": "beagle",
        "question_date": "2023/06/10 (Sat) 10:00",
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/22 (Mon) 09:00"],
        "haystack_sessions": [
            [{"role": "user" if t % 2 == 0 else "assistant", "content": _words(si, t)}
             for t in range(4)]
            for si in range(2)
        ],
    }


@pytest.fixture
def mod(monkeypatch):
    for var in ("TAOSMD_CONTEXT_MODE", "TAOSMD_LME_DATE_FRAME", "TAOSMD_LME_STREAMS",
                "TAOSMD_RERANK", "TAOSMD_DECOMPOSE", "TAOSMD_SELF_VERIFY", "TAOSMD_PRODUCT_CONFIG",
                "E059_TEST_KEY"):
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
    return m


def _parse(mod, tmp_path, extra=()):
    """Real CLI parse, so every flag is exercised as a user would type it."""
    argv = ["--limit", "1", "--llm", "--out", str(tmp_path / "out.json"), "--context", "product",
            "--reader-ctx-tokens", "100000", "--answer-limit", "24", *extra]
    return mod.build_parser().parse_args(argv)


async def _run(mod, monkeypatch, tmp_path, client, extra=()):
    args = _parse(mod, tmp_path, extra)
    monkeypatch.setattr(mod, "load_dataset", lambda: [_item()])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: client)
    await mod.run_benchmark(args=args)
    return json.loads((tmp_path / "out.json").read_text())


OPENAI = ["--llm-backend", "openai", "--llm-server-url", READER_URL, "--model", "qwen4"]


def _reader(client):
    return [c for c in client.calls if c["url"].endswith("/v1/chat/completions")]


def _judge(client):
    return [c for c in client.calls if c["url"].endswith("/api/chat")]


@pytest.mark.asyncio
async def test_openai_reader_request_and_external_judge(mod, monkeypatch, tmp_path):
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client,
                     [*OPENAI, "--reasoning-effort", "xhigh", "--max-tokens", "16384",
                      "--gen-temp", "1.0"])
    (call,) = _reader(client)
    assert call["url"] == READER_URL + "/v1/chat/completions"
    p = call["json"]
    assert p["model"] == "qwen4" and p["temperature"] == 1.0
    assert p["max_tokens"] == 16384 and p["reasoning_effort"] == "xhigh"
    assert p["messages"][0]["role"] == "user" and p["messages"][0]["content"].startswith(GUIDANCE)
    # judge: unchanged path, Ollama URL and judge model, never the reader endpoint
    (judge,) = _judge(client)
    assert judge["url"] == f"{mod.REMOTE_LLM_URL}/api/chat"
    assert judge["json"]["model"] == mod.JUDGE_MODEL
    assert doc["results"][0]["correct"] is True


@pytest.mark.asyncio
async def test_temperature_is_always_sent_and_optional_fields_are_not(mod, monkeypatch, tmp_path):
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client, OPENAI)
    p = _reader(client)[0]["json"]
    assert p["temperature"] == 0.0
    assert "max_tokens" not in p and "reasoning_effort" not in p
    assert doc["reader_provenance"]["temperature"] == 0.0


@pytest.mark.asyncio
async def test_only_answer_content_reaches_the_judge(mod, monkeypatch, tmp_path):
    client = _Client([_openai_body("Rex is a beagle", reasoning_content="SECRET-CHAIN poodle?")])
    await _run(mod, monkeypatch, tmp_path, client, OPENAI)
    judge_prompt = _judge(client)[0]["json"]["messages"][0]["content"]
    assert "Rex is a beagle" in judge_prompt
    assert "SECRET-CHAIN" not in judge_prompt


@pytest.mark.asyncio
async def test_empty_content_with_reasoning_is_not_scored_from_reasoning(mod, monkeypatch, tmp_path):
    client = _Client([_openai_body("", finish="length", reasoning_content="it is a beagle")])
    doc = await _run(mod, monkeypatch, tmp_path, client, OPENAI)
    assert doc["results"][0]["correct"] is False
    assert not _judge(client)
    assert doc["reader_summary"]["empty_answer_rate"] == 1.0
    assert doc["reader_summary"]["finish_reason_length_rate"] == 1.0


@pytest.mark.asyncio
async def test_provenance_and_per_request_usage(mod, monkeypatch, tmp_path):
    pf = tmp_path / "prefix.txt"
    pf.write_text("SYSTEM PREFIX\n")
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client,
                     [*OPENAI, "--system-prefix-file", str(pf), "--endpoint-label", "bench-gw",
                      "--taostask-ref", "lease-3", "--reasoning-effort", "low"])
    text = (tmp_path / "out.json").read_text()
    assert "reader.invalid" not in text
    assert doc["generator"] == "qwen4"
    assert doc["reader_provenance"] == {
        "backend": "openai",
        "endpoint": "http://bench-gw:30180",
        "model": "qwen4",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": None,
        "system_prefix_sha256": hashlib.sha256(b"SYSTEM PREFIX\n").hexdigest(),
        "guidance_as_system": False,
        "taostask_ref": "lease-3",
    }
    assert _reader(client)[0]["json"]["messages"][0] == {"role": "system", "content": "SYSTEM PREFIX\n"}
    prod = doc["results"][0]["product"]
    assert prod["prompt_eval_count"] == 1200
    assert prod["reader"].pop("wall_ms") >= 0
    assert prod["reader"] == {"queue_wait_ms": None, "upstream_ms": None, "job_id": None,
                              "finish_reason": "stop", "prompt_tokens": 1200, "cached_tokens": None, "completion_tokens": 50,
                              "reasoning_tokens": 44, "reasoning_tokens_source": "usage",
                              "answer_tokens": 6}
    assert doc["reader_summary"]["requests"] == 1


@pytest.mark.asyncio
async def test_bearer_token_from_env_only(mod, monkeypatch, tmp_path):
    monkeypatch.setenv("E059_TEST_KEY", "sk-test-not-real")
    client = _Client()
    await _run(mod, monkeypatch, tmp_path, client, [*OPENAI, "--api-key-env", "E059_TEST_KEY"])
    assert _reader(client)[0]["headers"] == {"Authorization": "Bearer sk-test-not-real"}
    assert not _judge(client)[0]["headers"]
    assert "sk-test-not-real" not in (tmp_path / "out.json").read_text()


@pytest.mark.asyncio
async def test_reader_http_failure_is_counted_not_scored(mod, monkeypatch, tmp_path):
    class Down(_Client):
        async def post(self, url, json=None, timeout=30, headers=None):
            if url.endswith("/v1/chat/completions"):
                raise httpx.ConnectError("down")
            return await super().post(url, json=json, timeout=timeout, headers=headers)

    with pytest.raises(SystemExit) as exc:
        await _run(mod, monkeypatch, tmp_path, Down(), OPENAI)
    assert exc.value.code == 1
    doc = json.loads((tmp_path / "out.json").read_text())
    assert doc["answer_failures"] == 1
    assert "ConnectError" in doc["results"][0]["product"]["answer_error"]


@pytest.mark.asyncio
async def test_guidance_as_system_openai(mod, monkeypatch, tmp_path):
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client, [*OPENAI, "--guidance-as-system"])
    msgs = _reader(client)[0]["json"]["messages"]
    assert msgs[0] == {"role": "system", "content": GUIDANCE}
    assert msgs[1]["role"] == "user" and "Question: What breed is Rex?" in msgs[1]["content"]
    assert doc["reader_provenance"]["guidance_as_system"] is True


@pytest.mark.asyncio
async def test_guidance_as_system_ollama(mod, monkeypatch, tmp_path):
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client, ["--guidance-as-system"])
    reader = [c for c in client.calls if c["json"]["options"].get("num_predict") == 100][0]
    msgs = reader["json"]["messages"]
    assert msgs[0] == {"role": "system", "content": GUIDANCE}
    assert msgs[1]["role"] == "user" and not msgs[1]["content"].startswith(GUIDANCE)
    assert msgs[1]["content"].rstrip().endswith("Answer:")
    assert reader["json"]["options"] == {"num_ctx": 115000, "temperature": 0, "num_predict": 100}
    assert doc["guidance_as_system"] is True


@pytest.mark.asyncio
async def test_default_reader_payload_is_unchanged(mod, monkeypatch, tmp_path):
    client = _Client()
    doc = await _run(mod, monkeypatch, tmp_path, client)
    reader = [c for c in client.calls if c["json"]["options"].get("num_predict") == 100][0]
    p = reader["json"]
    assert reader["url"] == f"{mod.REMOTE_LLM_URL}/api/chat"
    assert list(p) == ["model", "messages", "stream", "think", "truncate", "options"]
    assert p["model"] == mod.REMOTE_LLM_MODEL
    assert [m["role"] for m in p["messages"]] == ["user"]
    assert p["messages"][0]["content"].startswith(GUIDANCE)
    assert p["options"] == {"num_ctx": 115000, "temperature": 0, "num_predict": 100}
    assert reader["headers"] is None
    for key in ("reader_provenance", "reader_summary", "guidance_as_system", "taostask_ref"):
        assert key not in doc
    assert "reader" not in doc["results"][0]["product"]
    assert doc["generator"] == mod.REMOTE_LLM_MODEL


@pytest.mark.asyncio
async def test_taostask_ref_on_the_default_backend(mod, monkeypatch, tmp_path):
    doc = await _run(mod, monkeypatch, tmp_path, _Client(), ["--taostask-ref", "job-1"])
    assert doc["taostask_ref"] == "job-1"


@pytest.mark.parametrize("extra", [
    ["--reasoning-effort", "low"],
    ["--max-tokens", "64"],
    ["--endpoint-label", "x"],
])
def test_openai_only_flags_refused_on_ollama(mod, monkeypatch, tmp_path, extra):
    import asyncio
    args = _parse(mod, tmp_path, extra)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(mod.run_benchmark(args=args))
    assert exc.value.code == 2


@pytest.mark.parametrize("drop", ["--context", "--llm", "--model"])
def test_openai_needs_product_mode_llm_and_model(mod, monkeypatch, tmp_path, drop):
    import asyncio
    args = _parse(mod, tmp_path, OPENAI)
    if drop == "--context":
        args.context = "legacy"
    elif drop == "--llm":
        args.llm = False
    else:
        args.model = None
    with pytest.raises(SystemExit) as exc:
        asyncio.run(mod.run_benchmark(args=args))
    assert exc.value.code == 2


def test_token_on_argv_is_refused(mod, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _parse(mod, tmp_path, [*OPENAI, "--api-key", "sk-test-not-real"])
    assert "sk-test-not-real" not in capsys.readouterr().err


@pytest.mark.asyncio
async def test_reader_http_status_error_does_not_leak_the_host(mod, monkeypatch, tmp_path):
    class Unauthorized(_Client):
        async def post(self, url, json=None, timeout=30, headers=None):
            if url.endswith("/v1/chat/completions"):
                return httpx.Response(401, request=httpx.Request("POST", url))
            return await super().post(url, json=json, timeout=timeout, headers=headers)

    with pytest.raises(SystemExit):
        await _run(mod, monkeypatch, tmp_path, Unauthorized(), OPENAI)
    text = (tmp_path / "out.json").read_text()
    assert "reader.invalid" not in text
    assert "401" in json.loads(text)["results"][0]["product"]["answer_error"]


@pytest.mark.asyncio
async def test_gateway_headers_recorded_and_summarised(mod, monkeypatch, tmp_path):
    class WithHeaders(_Client):
        async def post(self, url, json=None, timeout=30, headers=None):
            resp = await super().post(url, json=json, timeout=timeout, headers=headers)
            if url.endswith("/v1/chat/completions"):
                resp.headers = httpx.Headers({"X-Taos-Queue-Wait-Ms": "12", "X-Taos-Upstream-Ms": "800",
                                              "X-Taos-Job-Id": "job-9"})
            return resp

    doc = await _run(mod, monkeypatch, tmp_path, WithHeaders(), OPENAI)
    r = doc["results"][0]["product"]["reader"]
    assert (r["queue_wait_ms"], r["upstream_ms"], r["job_id"]) == (12.0, 800.0, "job-9")
    assert doc["reader_summary"]["upstream_ms_p50"] == 800.0
    assert "wall_ms_p95" in doc["reader_summary"]


@pytest.mark.asyncio
async def test_reader_error_names_the_original_type_once(mod, monkeypatch, tmp_path):
    class Down(_Client):
        async def post(self, url, json=None, timeout=30, headers=None):
            if url.endswith("/v1/chat/completions"):
                raise httpx.ConnectError("down")
            return await super().post(url, json=json, timeout=timeout, headers=headers)

    with pytest.raises(SystemExit):
        await _run(mod, monkeypatch, tmp_path, Down(), OPENAI)
    err = json.loads((tmp_path / "out.json").read_text())["results"][0]["product"]["answer_error"]
    assert err == "ConnectError: down"
