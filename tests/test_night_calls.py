"""Tests for strict night model calls (tsk-jhgoy2)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from taosmd.llm_complete import llm_complete, llm_complete_strict
from taosmd.night_pieces import PieceFailed, facts_of_piece, summarise_piece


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


# --- reason mapping tests (one per reason) ---

def _piece():
    return [{"turn": 0, "role": "user", "text": f"hi {MARKER}", "timestamp": 1, "id": "t1"}]


def test_reason_http_ollama():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert exc.value.reason == "http"
        assert "SENSITIVE_SESSION_MARKER" not in str(exc.value)

    _run(run())


def test_reason_timeout_openai():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OPENAI, "m", agent_name="a", api="openai")
        await client.aclose()
        assert exc.value.reason == "timeout"
        assert MARKER not in str(exc.value)

    _run(run())


def test_reason_too_long_ollama():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "too big"})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert exc.value.reason == "too_long"

    _run(run())


def test_reason_cut_openai_finish_reason_length():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OPENAI, "m", agent_name="a", api="openai")
        await client.aclose()
        assert exc.value.reason == "cut"

    _run(run())


def test_reason_cut_ollama_missing_done_reason():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "{}", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert exc.value.reason == "cut"

    _run(run())


def test_reason_empty_ollama():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "   ", "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert exc.value.reason == "empty"

    _run(run())


def test_reason_unreadable_openai():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "not json at all"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OPENAI, "m", agent_name="a", api="openai")
        await client.aclose()
        assert exc.value.reason == "unreadable"

    _run(run())


def test_reason_context_ollama():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"response": "{}", "done_reason": "stop", "prompt_eval_count": 7000, "eval_count": 2000},
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama", num_ctx=8192)
        await client.aclose()
        assert exc.value.reason == "context"

    _run(run())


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
        assert "middle marker 12345" in prompt
        assert "A" * 2000 in prompt
        assert "B" * 3977 in prompt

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
        assert "middle marker 12345" in prompt
        assert "A" * 2000 in prompt
        assert "B" * 3977 in prompt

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


def test_fact_source_line_matches_split_turn_whitespace_normalized():
    # Simulate a split turn: same turn/id/timestamp appears as two parts
    piece = [
        {"turn": 7, "role": "user", "text": "Alice   uses\nLinux   daily.", "timestamp": 200.0, "id": "id-7", "start": 0, "end": 26},
    ]
    response = json.dumps([
        {"subject": "Alice", "predicate": "uses", "object": "Linux", "source_line": "Alice uses Linux daily."},
    ])

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": response, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await facts_of_piece(piece, client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert out["dropped"] == 0
        assert out["facts"][0]["turn"] == 7
        assert out["facts"][0]["id"] == "id-7"
        assert out["facts"][0]["timestamp"] == 200.0

    _run(run())


# --- PieceFailed message does not contain session marker ---

def test_piece_failed_message_has_no_session_text():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="bad")

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(PieceFailed) as exc:
            await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        msg = str(exc.value)
        assert MARKER not in msg
        assert "SENSITIVE_SESSION_MARKER" not in msg
        assert "model=m" in msg
        assert "reason=http" in msg

    _run(run())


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


# --- regex fallback replaced by stub that raises and is never called ---

def test_no_regex_fallback_used(monkeypatch):
    import taosmd.memory_extractor as me

    def boom(*a, **k):
        raise AssertionError("regex fallback must not be called")

    monkeypatch.setattr(me, "extract_facts_from_text", boom)

    response = json.dumps([{"subject": "A", "predicate": "is", "object": "B", "source_line": "A is B."}])
    piece = [{"turn": 0, "role": "user", "text": "A is B.", "timestamp": 1, "id": "x"}]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": response, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await facts_of_piece(piece, client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert out["dropped"] == 0
        assert len(out["facts"]) == 1

    _run(run())


def test_summarise_no_fallback_used(monkeypatch):
    import taosmd.crystallize as cr

    def boom(*a, **k):
        raise AssertionError("fallback crystallize must not be called")

    monkeypatch.setattr(cr.CrystalStore, "_fallback_crystallize", boom)

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": '{"narrative":"ok","outcomes":["x"],"lessons":[]}', "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await summarise_piece(_piece(), client, OLLAMA, "m", agent_name="a", api="ollama")
        await client.aclose()
        assert out["narrative"] == "ok"

    _run(run())
