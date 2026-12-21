"""Tests for the A2A sender intent field (``request`` | ``inform`` | ``done``).

The bus reply wakes its sender. A sender must be able to say whether a
message asks for an answer (``request``), only informs (``inform``) or
reports finished work (``done``). ``a2a_inbox_unhandled`` must not list
inform/done mail, because those need no answer.

Mirrors the existing ``kind`` field exactly: validated, stored on the
envelope, returned on every read path. A row stored before this change
(archive data with no ``intent`` key) reads back as ``request``.

RED-FIRST for tsk-hjxnmv: these tests fail on master.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import archive as taosmd_archive
from taosmd import http_server, service


def _patch_embedder(stores: dict) -> None:
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def intent_data_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "taosmd-a2a-intent"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    yield data_dir
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _setup_stores(data_dir):
    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    return stores


def _send(data_dir, sender, body, **kwargs):
    return asyncio.run(service.a2a_send(sender, body, data_dir=str(data_dir), **kwargs))


def _unhandled(data_dir, consumer, **kwargs):
    return asyncio.run(
        service.a2a_inbox_unhandled(consumer, data_dir=str(data_dir), **kwargs)
    )


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """HTTP server on an ephemeral port against an isolated data dir."""
    data_dir = tmp_path / "taosmd-a2a-intent-http"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        for s in list(taosmd_api._stores_cache.values()):
            for store in (s.get("archive"), s.get("vector"), s.get("kg")):
                if store and hasattr(store, "close"):
                    try:
                        httpd.service_loop.run(store.close())
                    except Exception:
                        pass
        httpd.service_loop.close()


def _post(url: str, payload) -> tuple[int, dict]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    return _http_send(req)


def _get(url: str) -> tuple[int, dict]:
    return _http_send(urllib.request.Request(url, method="GET"))


def _http_send(req) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def _inbox(data_dir, consumer, **kwargs):
    return asyncio.run(
        service.a2a_inbox(consumer, data_dir=str(data_dir), **kwargs)
    )


# ---------------------------------------------------------------------------
# (a) intent='inform' is stored and echoed in the receipt
# ---------------------------------------------------------------------------

def test_a2a_send_intent_inform_stored_and_receipt(intent_data_dir):
    _setup_stores(intent_data_dir)
    receipt = _send(intent_data_dir, "agentA", "heads up", intent="inform")
    assert receipt["intent"] == "inform"
    stores = asyncio.run(taosmd_api._ensure_stores(str(intent_data_dir)))
    stored = asyncio.run(stores["archive"].get_event(receipt["id"]))
    assert json.loads(stored["data_json"])["intent"] == "inform"


def test_a2a_send_intent_done_stored_and_receipt(intent_data_dir):
    _setup_stores(intent_data_dir)
    receipt = _send(intent_data_dir, "agentA", "work finished", intent="done")
    assert receipt["intent"] == "done"


# ---------------------------------------------------------------------------
# (b) no intent defaults to 'request' in the receipt and on reads
# ---------------------------------------------------------------------------

def test_a2a_send_default_intent_request_receipt(intent_data_dir):
    _setup_stores(intent_data_dir)
    receipt = _send(intent_data_dir, "agentA", "please answer")
    assert receipt["intent"] == "request"


def test_a2a_send_default_intent_request_reads(intent_data_dir):
    _setup_stores(intent_data_dir)
    receipt = _send(intent_data_dir, "agentA", "please answer")
    feed = asyncio.run(service.a2a_feed(thread="general", data_dir=str(intent_data_dir)))
    by_id = {m["id"]: m for m in feed}
    assert by_id[receipt["id"]]["intent"] == "request"


# ---------------------------------------------------------------------------
# (c) intent='bogus' raises ValueError; HTTP 400 via the endpoint
# ---------------------------------------------------------------------------

def test_a2a_send_intent_bogus_raises(intent_data_dir):
    _setup_stores(intent_data_dir)
    with pytest.raises(ValueError) as exc:
        _send(intent_data_dir, "agentA", "x", intent="bogus")
    assert "intent" in str(exc.value)


def test_a2a_import_intent_bogus_raises(intent_data_dir):
    _setup_stores(intent_data_dir)
    with pytest.raises(ValueError) as exc:
        asyncio.run(service.a2a_import(
            [{"from": "agentA", "body": "x", "intent": "bogus"}],
            data_dir=str(intent_data_dir),
        ))
    assert "intent" in str(exc.value)


def test_http_a2a_send_intent_bogus_returns_400(live_server):
    """POST /a2a/send with an unknown intent must 400 naming the allowed set."""
    status, body = _post(
        f"{live_server}/a2a/send",
        {"from": "agentA", "body": "msg", "thread": "intent-bad",
         "intent": "bogus"},
    )
    assert status == 400, body
    err = body["error"].lower()
    assert "inform" in err and "request" in err

    # The rejected send must not have been stored or readable.
    status, body = _get(f"{live_server}/a2a/messages?thread=intent-bad")
    assert status == 200, body
    assert body["messages"] == []


# ---------------------------------------------------------------------------
# (d) a message stored before this change reads back as intent='request'
# ---------------------------------------------------------------------------

def test_old_message_without_intent_reads_as_request(intent_data_dir):
    _setup_stores(intent_data_dir)
    stores = asyncio.run(taosmd_api._ensure_stores(str(intent_data_dir)))
    row_id = asyncio.run(stores["archive"].record(
        event_type=taosmd_archive.EVENT_A2A,
        data={"from": "agentA", "body": "legacy message", "thread": "general",
              "kind": "chat"},
        agent_name="agentA",
        app_id="general",
        summary="legacy message",
    ))
    feed = asyncio.run(service.a2a_feed(thread="general", data_dir=str(intent_data_dir)))
    by_id = {m["id"]: m for m in feed}
    assert by_id[row_id]["intent"] == "request"

    thread = asyncio.run(service.a2a_thread_messages(
        thread="general", data_dir=str(intent_data_dir)))
    assert thread["messages"][0]["intent"] == "request"


# ---------------------------------------------------------------------------
# (e) unhandled excludes inform/done, filter runs before the limit
# ---------------------------------------------------------------------------

def test_unhandled_excludes_inform_and_done(intent_data_dir):
    _setup_stores(intent_data_dir)
    _send(intent_data_dir, "agentA", "hi @alice", intent="inform")
    _send(intent_data_dir, "agentA", "done @alice", intent="done")
    req = _send(intent_data_dir, "agentA", "need answer @alice", intent="request")

    msgs = _unhandled(intent_data_dir, "alice")
    assert [m["id"] for m in msgs] == [req["id"]]


def test_unhandled_filter_runs_before_limit(intent_data_dir):
    _setup_stores(intent_data_dir)
    for i in range(3):
        _send(intent_data_dir, "agentA", f"inform {i} @alice", intent="inform")
    req = _send(intent_data_dir, "agentA", "need answer @alice", intent="request")

    msgs = _unhandled(intent_data_dir, "alice", limit=1)
    assert [m["id"] for m in msgs] == [req["id"]]


def test_plain_inbox_does_not_filter_intents(intent_data_dir):
    _setup_stores(intent_data_dir)
    _send(intent_data_dir, "agentA", "inform @alice", intent="inform")
    _send(intent_data_dir, "agentA", "done @alice", intent="done")
    _send(intent_data_dir, "agentA", "need answer @alice", intent="request")

    inbox = _inbox(intent_data_dir, "alice")
    assert len(inbox) == 3


# ---------------------------------------------------------------------------
# (f) GET /a2a/messages and thread read return the intent field
# ---------------------------------------------------------------------------

def test_feed_returns_intent(intent_data_dir):
    _setup_stores(intent_data_dir)
    _send(intent_data_dir, "agentA", "hi", intent="inform")
    _send(intent_data_dir, "agentA", "please", intent="request")
    feed = asyncio.run(service.a2a_feed(thread="general", data_dir=str(intent_data_dir)))
    intents = {m["body"]: m["intent"] for m in feed}
    assert intents["hi"] == "inform"
    assert intents["please"] == "request"


def test_thread_messages_return_intent(intent_data_dir):
    _setup_stores(intent_data_dir)
    _send(intent_data_dir, "agentA", "hi", thread="chan", intent="done")
    thread = asyncio.run(service.a2a_thread_messages(
        thread="chan", data_dir=str(intent_data_dir)))
    assert thread["messages"][0]["intent"] == "done"


def test_mentions_feed_returns_intent(intent_data_dir):
    _setup_stores(intent_data_dir)
    _send(intent_data_dir, "agentA", "hi @bob", intent="inform")
    rows = asyncio.run(service.a2a_mentions_feed("bob", data_dir=str(intent_data_dir)))
    assert rows[0]["intent"] == "inform"


# ---------------------------------------------------------------------------
# (g) import dedup key: an envelope imported with no intent hashes to the same
# key as master, so a replay of a pre-upgrade import is deduped. CodeRabbit
# finding: adding an "intent" key to the dedup dict changed the key for the
# default intent.
# ---------------------------------------------------------------------------

def _master_key(f: str, b: str, t: str) -> str:
    return hashlib.sha256(
        json.dumps({
            "from": f, "body": b, "thread": t,
            "reply_to": None, "refs": None, "blocks": None,
            "kind": "chat", "recipient": None,
        }).encode(),
    ).hexdigest()


def _archive_for(data_dir):
    return asyncio.run(taosmd_api._ensure_stores(str(data_dir)))["archive"]


def test_import_request_envelope_dedup_key_matches_master(intent_data_dir):
    _setup_stores(intent_data_dir)
    archive = _archive_for(intent_data_dir)
    envelope = {"from": "agentA", "body": "legacy replay", "thread": "general"}
    key = _master_key("agentA", "legacy replay", "general")
    asyncio.run(archive.record_import_dedup(key, 1))

    result = asyncio.run(service.a2a_import([envelope], data_dir=str(intent_data_dir)))
    assert result["imported"] == 0, result
    assert result["deduped"] == 1, result


def test_import_inform_envelope_does_not_match_legacy_key(intent_data_dir):
    _setup_stores(intent_data_dir)
    archive = _archive_for(intent_data_dir)
    envelope = {"from": "agentA", "body": "inform replay", "thread": "general"}
    key = _master_key("agentA", "inform replay", "general")
    asyncio.run(archive.record_import_dedup(key, 1))

    result = asyncio.run(service.a2a_import(
        [{**envelope, "intent": "inform"}], data_dir=str(intent_data_dir)))
    assert result["imported"] == 1, result
    assert result["deduped"] == 0, result
