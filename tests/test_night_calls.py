"""Tests for strict night model calls (tsk-jhgoy2)."""

from __future__ import annotations

import asyncio
import json
import traceback

import httpx
import pytest

from taosmd.llm_complete import llm_complete, llm_complete_strict
from taosmd.night_pieces import PieceFailed, facts_of_piece, session_pieces, summarise_piece


OLLAMA = "http://ollama.test"
OPENAI = "http://openai.test"
MARKER = "SENSITIVE_SESSION_MARKER_DO_NOT_LEAK_9f3a"


def _run(coro):
    return asyncio.run(coro)


def _ollama_ok(text='{"narrative":"n","outcomes":[],"lessons":[]}'):
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        return httpx.Response(
            200,
            json={
                "response": text,
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _openai_ok(text='{"narrative":"n","outcomes":[],"lessons":[]}'):
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# --- llm_complete_strict good answers ---

def test_strict_ollama_good_answer():
    async def run():
        client = _ollama_ok('hello')
        out = await llm_complete_strict(
            client, OLLAMA, "m", "p", api="ollama", max_tokens=100, num_ctx=2048, timeout=30
        )
        await client.aclose()
        assert out == {
            "text": "hello",
            "stop_reason": "stop",
            "prompt_tokens": 10,
            "output_tokens": 5,
        }

    _run(run())


def test_strict_openai_good_answer():
    async def run():
        client = _openai_ok('hello')
        out = await llm_complete_strict(
            client, OPENAI, "m", "p", api="openai", max_tokens=100, num_ctx=2048, timeout=30
        )
        await client.aclose()
        assert out == {
            "text": "hello",
            "stop_reason": "stop",
            "prompt_tokens": 10,
            "output_tokens": 5,
        }

    _run(run())


def _piece():
    return [{"turn": 0, "role": "user", "text": f"hi {MARKER}", "timestamp": 1, "id": "t1"}]


SERVERS = [("ollama", OLLAMA), ("openai", OPENAI)]
CALLS = [summarise_piece, facts_of_piece]
GOOD_SUMMARY = '{"narrative":"ok","outcomes":["x"],"lessons":[]}'


def _answer(api, text, stop="stop", tokens=(10, 5)):
    """A 200 answer in the dialect of the server."""
    if api == "ollama":
        body = {"response": text, "prompt_eval_count": tokens[0], "eval_count": tokens[1]}
        if stop is not None:
            body["done_reason"] = stop
        return httpx.Response(200, json=body)
    choice = {"message": {"content": text}}
    if stop is not None:
        choice["finish_reason"] = stop
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


async def _call(fn, api, url, response, piece=None, **kw):
    def handler(request):
        if isinstance(response, type):
            raise response("failed", request=request)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await fn(piece or _piece(), client, url, "m", agent_name="a", api=api, **kw)


# --- one failure per reason, for both servers and both calls ---

def _failures(api):
    yield "http", httpx.Response(500, text=MARKER)
    yield "http", httpx.ConnectError
    yield "timeout", httpx.ReadTimeout
    yield "too_long", httpx.Response(400, json={"error": MARKER})
    yield "cut", _answer(api, GOOD_SUMMARY, stop="length")
    yield "cut", _answer(api, GOOD_SUMMARY, stop=None)
    yield "empty", _answer(api, "  ")
    yield "empty", _answer(api, None)
    yield "unreadable", _answer(api, f"not json {MARKER}")
    yield "unreadable", _answer(api, f'"{MARKER}"')
    yield "unreadable", _answer(api, {"narrative": MARKER})
    yield "unreadable", httpx.Response(200, text=f"<html>{MARKER}")
    yield "unreadable", httpx.Response(200, json=[MARKER])


@pytest.mark.parametrize("fn", CALLS)
@pytest.mark.parametrize("api,url", SERVERS)
def test_every_failure_has_its_reason_and_no_fallback(fn, api, url, monkeypatch):
    import taosmd.crystallize as cr
    import taosmd.memory_extractor as me

    def boom(*a, **k):
        raise AssertionError("a fallback must not be called")

    monkeypatch.setattr(me, "extract_facts_from_text", boom)
    monkeypatch.setattr(cr.CrystalStore, "_fallback_crystallize", boom)

    for reason, response in _failures(api):
        with pytest.raises(PieceFailed) as exc:
            _run(_call(fn, api, url, response))
        assert exc.value.reason == reason, response
        assert "m" == exc.value.model
        assert "model=m" in str(exc.value)
        assert MARKER not in "".join(traceback.format_exception(exc.value))


def test_context_is_checked_for_ollama_only():
    full = (8000, 193)
    with pytest.raises(PieceFailed) as exc:
        _run(_call(summarise_piece, "ollama", OLLAMA, _answer("ollama", GOOD_SUMMARY, tokens=full)))
    assert exc.value.reason == "context"
    exact = _answer("ollama", GOOD_SUMMARY, tokens=(8000, 192))
    assert _run(_call(summarise_piece, "ollama", OLLAMA, exact))["narrative"] == "ok"
    other = _answer("openai", GOOD_SUMMARY, tokens=full)
    assert _run(_call(summarise_piece, "openai", OPENAI, other))["narrative"] == "ok"


@pytest.mark.parametrize("text,reason", [
    ('{"narrative":" ","outcomes":[],"lessons":[]}', "empty"),
    ('{"outcomes":[],"lessons":[]}', "unreadable"),
    ('{"narrative":"ok","outcomes":"x","lessons":[]}', "unreadable"),
    ('{"narrative":"ok","outcomes":[],"lessons":[1]}', "unreadable"),
    ('{"narrative":"ok","outcomes":[],"lessons":[]} and more', "unreadable"),
])
def test_summary_of_the_wrong_shape_fails(text, reason):
    with pytest.raises(PieceFailed) as exc:
        _run(_call(summarise_piece, "ollama", OLLAMA, _answer("ollama", text)))
    assert exc.value.reason == reason


@pytest.mark.parametrize("api,url", SERVERS)
def test_good_answers_with_and_without_a_fence(api, url):
    want = {"narrative": "ok", "outcomes": ["x"], "lessons": []}
    for text in (GOOD_SUMMARY, f"```json\n{GOOD_SUMMARY}\n```"):
        assert _run(_call(summarise_piece, api, url, _answer(api, text))) == want
    assert _run(_call(facts_of_piece, api, url, _answer(api, "[]"))) == {"facts": [], "dropped": 0}


def test_an_unknown_argument_is_refused():
    with pytest.raises(TypeError):
        _run(_call(summarise_piece, "ollama", OLLAMA, _answer("ollama", GOOD_SUMMARY), sede=1))


def test_seed_and_temperature_are_sent():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return _answer("ollama", GOOD_SUMMARY)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await summarise_piece(
                _piece(), client, OLLAMA, "m", agent_name="a", api="ollama", seed=7, temperature=0.3
            )

    _run(run())
    assert seen["options"]["seed"] == 7
    assert seen["options"]["temperature"] == 0.3


# --- full 6000-char piece text is in request for both prompts ---

def _big_piece():
    text = ("A" * 2000) + (" middle marker 12345 ") + ("B" * 3979)
    assert len(text) == 6000
    return [{"turn": 0, "role": "user", "text": text, "timestamp": 1, "id": "t1"}]


def test_full_piece_text_in_summary_request_ollama():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"response": '{"narrative":"ok","outcomes":[],"lessons":[]}', "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await summarise_piece(_big_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        prompt = seen["body"]["prompt"]
        assert f"user: {_big_piece()[0]['text']}\n" in prompt

    _run(run())


def test_full_piece_text_in_facts_request_openai():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "[]"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await facts_of_piece(_big_piece(), client, OPENAI, "m", agent_name="a", api="openai")
        await client.aclose()
        prompt = seen["body"]["messages"][0]["content"]
        assert f"user: {_big_piece()[0]['text']}\n" in prompt

    _run(run())


# --- Ollama strict request has truncate/shift/num_ctx ---

def test_ollama_strict_request_flags_and_num_ctx():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"response": "ok", "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await llm_complete_strict(client, OLLAMA, "m", "p", api="ollama", max_tokens=77, num_ctx=4096, timeout=5)
        await client.aclose()
        body = seen["body"]
        assert body["truncate"] is False
        assert body["shift"] is False
        assert body["options"]["num_ctx"] == 4096
        assert body["options"]["num_predict"] == 77
        assert body["stream"] is False

    _run(run())


# --- fact source_line validation + metadata ---

def test_fact_source_line_dropped_and_good_fact_has_metadata():
    piece = [
        {"turn": 2, "role": "user", "text": "Alice uses Linux daily.", "timestamp": 100.5, "id": "id-2"},
        {"turn": 3, "role": "assistant", "text": "Bob likes tea.", "timestamp": 101.5, "id": "id-3"},
    ]
    response = json.dumps([
        {"subject": "Alice", "predicate": "uses", "object": "Linux", "source_line": "Alice uses Linux daily."},
        {"subject": "Bob", "predicate": "likes", "object": "coffee", "source_line": "Bob likes coffee."},
    ])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": response, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await facts_of_piece(piece, client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert out["dropped"] == 1
        assert out["facts"] == [{
            "subject": "Alice",
            "predicate": "uses",
            "object": "Linux",
            "source_line": "Alice uses Linux daily.",
            "turn": 2,
            "id": "id-2",
            "timestamp": 100.5,
        }]

    _run(run())


def test_fact_from_a_split_turn():
    first = "Alice   uses\nLinux   daily. " + "x" * 180
    turns = [{"role": "user", "content": first + " Bob likes tea.", "timestamp": 200.0, "id": "id-7"}]
    pieces = session_pieces(turns, max_chars=200)
    assert len(pieces) == 2
    answer = _answer("ollama", json.dumps([
        {"subject": "Alice", "predicate": "uses", "object": "Linux", "source_line": "Alice uses Linux daily."},
        {"subject": "Bob", "predicate": "likes", "object": "tea", "source_line": "Bob likes tea."},
        "not a fact",
        {"subject": "", "predicate": "likes", "object": "tea", "source_line": "Bob likes tea."},
    ]))
    got = [_run(_call(facts_of_piece, "ollama", OLLAMA, answer, piece)) for piece in pieces]
    assert [[f["subject"] for f in g["facts"]] for g in got] == [["Alice"], ["Bob"]]
    assert [g["dropped"] for g in got] == [3, 3]
    for g in got:
        fact = g["facts"][0]
        assert (fact["turn"], fact["id"], fact["timestamp"]) == (0, "id-7", 200.0)


# --- llm_complete bodies unchanged for both server kinds ---

def test_llm_complete_ollama_body_unchanged():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        return httpx.Response(200, json={"response": "ok"})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await llm_complete(client, OLLAMA, "mymodel", "myprompt", api="ollama", temperature=0.2, max_tokens=400)
        await client.aclose()
        assert out == "ok"
        assert seen["path"] == "/api/generate"
        assert seen["body"] == {
            "model": "mymodel",
            "prompt": "myprompt",
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 400},
        }

    _run(run())


def test_llm_complete_openai_body_unchanged():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["path"] = request.url.path
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await llm_complete(client, OPENAI, "mymodel", "myprompt", api="openai", temperature=0.2, max_tokens=400)
        await client.aclose()
        assert out == "ok"
        assert seen["path"] == "/v1/chat/completions"
        assert seen["body"] == {
            "model": "mymodel",
            "messages": [{"role": "user", "content": "myprompt"}],
            "temperature": 0.2,
            "max_tokens": 400,
        }

    _run(run())
