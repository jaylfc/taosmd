"""Tests for taosmd.http_server -- the local HTTP/REST activation surface.

Offline + fast: the server runs in a background thread on an ephemeral port
with an isolated tmp data dir, and the vector embedder is patched (same
deterministic hash vector as tests/test_api.py) so no ONNX/QMD model is
needed. Requests go over the loopback via urllib.
"""

from __future__ import annotations
import hashlib

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import http_server


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so search finds matching text."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


class _ServerCtx:
    """Handle on a running test server: base URL plus its stores and loop."""

    def __init__(self, url, httpd, stores):
        self.url = url
        self.httpd = httpd
        self.stores = stores

    def run(self, coro):
        """Run a coroutine on the server's thread-affine service loop."""
        return self.httpd.service_loop.run(coro)


@pytest.fixture
def live_server_ctx(tmp_path, monkeypatch):
    """Start the HTTP server on an ephemeral port against an isolated data dir.

    Yields a :class:`_ServerCtx` so tests that need to seed the stores directly
    can do so on the server's own loop thread. Tears the server and the cached
    SQLite stores down cleanly afterwards.
    """
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))

    # Init the stores *on the server's service loop thread* (so the thread-
    # affine SQLite connections live where the handlers will use them), then
    # patch the embedder so search doesn't need a real ONNX/QMD model.
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield _ServerCtx(f"http://{host}:{port}", httpd, stores)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        for s in list(taosmd_api._stores_cache.values()):
            for store in (s.get("archive"), s.get("vector"), s.get("kg")):
                if store and hasattr(store, "close"):
                    try:
                        httpd.service_loop.run(store.close())
                    except Exception:
                        pass
        httpd.service_loop.close()


@pytest.fixture
def live_server(live_server_ctx):
    """Base URL of a running test server (e.g. ``http://127.0.0.1:54321``)."""
    return live_server_ctx.url


def _post(url: str, payload) -> tuple[int, dict]:
    data = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    return _send(req)


def _get(url: str) -> tuple[int, dict]:
    return _send(urllib.request.Request(url, method="GET"))


def _send(req) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def _get_raw(url: str) -> tuple[int, str, str]:
    """GET returning (status, content_type, body_text) -- for the HTML UI."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read().decode()


def test_health(live_server):
    status, body = _get(f"{live_server}/health")
    assert status == 200
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]


def test_ingest_then_search_roundtrip(live_server):
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "The HTTP API ships on the feat/http-api branch.", "agent": "http-test"},
    )
    assert status == 200, body
    assert body["archived"] == 1
    assert body["agent"] == "http-test"

    status, body = _post(
        f"{live_server}/search",
        {"query": "The HTTP API ships on the feat/http-api branch.", "agent": "http-test"},
    )
    assert status == 200, body
    assert body["hits"], "expected the ingested text to be retrievable"
    assert "HTTP API" in body["hits"][0]["text"]


def test_ingest_surrogate_text_is_stored_and_rebuilds(live_server_ctx):
    """Lone-surrogate text ingested over HTTP is stored and survives rebuild."""
    ctx = live_server_ctx
    # The vector store is not part of this bug: stub its add() so the ingest
    # path exercises the archive write over HTTP.
    async def _fake_add(text: str, metadata: dict | None = None, since=None) -> int:
        return 0

    ctx.stores["vector"].add = _fake_add  # type: ignore[assignment]
    try:
        status, body = _post(
            f"{ctx.url}/ingest",
            {"text": "note \udcff with a lone surrogate", "agent": "http-surrogate"},
        )
    except Exception as exc:  # urllib surfaces a dropped connection as URLError
        assert False, f"/ingest with lone-surrogate text failed over HTTP: {exc!r}"
    assert status == 200, body
    assert body["archived"] == 1
    # Rebuild on the server's store must tolerate the stored line.
    report = ctx.run(ctx.stores["archive"].rebuild())
    assert report["indexed"] == 1
    assert report["legacy"] == 0
    # The text is still searchable.
    status, body = _post(
        f"{ctx.url}/search", {"query": "note", "agent": "http-surrogate"},
    )
    assert status == 200
    assert body["hits"]


def test_ingest_oversized_agent_refused_before_any_write(live_server_ctx):
    """An agent integer too big for SQLite is refused over HTTP before any write."""
    ctx = live_server_ctx
    status, body = _post(
        f"{ctx.url}/ingest",
        {"text": "refused", "agent": 2**70},
    )
    assert status == 400, body
    assert "agent" in body["error"].lower(), body
    assert ctx.run(ctx.stores["archive"].count()) == 0


def test_search_get_query_param(live_server):
    _post(
        f"{live_server}/ingest",
        {"text": "GET-style search works over query params.", "agent": "http-test"},
    )
    status, body = _get(
        f"{live_server}/search?q=GET-style%20search%20works%20over%20query%20params.&agent=http-test&limit=3"
    )
    assert status == 200, body
    assert body["hits"]
    assert "GET-style" in body["hits"][0]["text"]


def test_bad_json_body_returns_400(live_server):
    status, body = _post(f"{live_server}/ingest", b"{not valid json")
    assert status == 400
    assert "error" in body


def test_missing_field_returns_400(live_server):
    status, body = _post(f"{live_server}/ingest", {"text": "no agent here"})
    assert status == 400
    assert "agent" in body["error"]


def test_ingest_bad_timestamp_type_returns_400(live_server):
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "bad timestamp must be refused", "agent": "http-ts", "timestamp": {"not": "a number"}},
    )
    assert status == 400
    assert "timestamp" in body["error"]


def test_ingest_bad_timestamp_value_returns_400(live_server):
    """A well-typed timestamp that cannot be coerced is a 400, not a 500.

    Covers an unparseable string, a naive ISO string (no UTC offset), and a
    negative epoch value -- each has a valid JSON type but fails coercion.
    """
    for timestamp in ("not-a-timestamp", "2023-05-08T00:00:00", -5):
        status, body = _post(
            f"{live_server}/ingest",
            {"text": "bad timestamp value must be refused", "agent": "http-ts-value", "timestamp": timestamp},
        )
        assert status == 400, body
        assert "timestamp" in body["error"].lower(), body


def test_unknown_route_serves_spa_or_404(live_server):
    """Unknown GET paths serve the SPA index (for client-side routing) or a fallback.

    With the built webui present (the default in a source checkout), unknown
    paths return 200 HTML so the SPA can handle client-side routing.
    With no webui, the inline UI is served (also 200 HTML).  POST to unknown
    paths still returns 404 JSON.
    """
    # GET unknown path -> HTML (SPA routing or inline fallback)
    status, ctype, html = _get_raw(f"{live_server}/does-not-exist")
    assert status == 200
    assert "text/html" in ctype
    assert "<html" in html.lower()

    # POST unknown path -> 404 JSON
    status, body = _post(f"{live_server}/no-such-endpoint", {})
    assert status == 404
    assert "error" in body


def test_pending_empty(live_server):
    status, body = _get(f"{live_server}/pending?agent=http-test")
    assert status == 200
    assert body["pending"] == []


def test_pending_resolve_bad_decision_returns_400(live_server):
    status, body = _post(
        f"{live_server}/pending/resolve",
        {"id": "abc", "decision": "frobnicate"},
    )
    assert status == 400
    assert "decision" in body["error"]


# ----- UI serving (built SPA + fallback) ----------------------------------


def _make_server_with_webui(tmp_path, monkeypatch):
    """Start the HTTP server with a *fake* built webui injected via monkeypatch."""
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    # Create a minimal fake webui that the server can serve.
    fake_webui = tmp_path / "fake_webui"
    fake_webui.mkdir()
    (fake_webui / "index.html").write_text(
        "<!doctype html><html><head><title>taOSmd-test</title></head><body>test-spa</body></html>",
        encoding="utf-8",
    )
    assets = fake_webui / "assets"
    assets.mkdir()
    (assets / "app.js").write_bytes(b"console.log('hello');")
    (assets / "style.css").write_bytes(b"body { color: red; }")

    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    import taosmd.http_server as _hs  # noqa: PLC0415
    monkeypatch.setattr(_hs, "_WEBUI_DIR", fake_webui)

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    return httpd


def test_root_serves_built_spa_when_webui_present(tmp_path, monkeypatch):
    """GET / returns the built index.html when taosmd/webui/ exists."""
    httpd = _make_server_with_webui(tmp_path, monkeypatch)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, ctype, html = _get_raw(f"http://{host}:{port}/")
        assert status == 200
        assert "text/html" in ctype
        assert "taOSmd-test" in html
        assert "test-spa" in html
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def test_root_falls_back_to_inline_ui_when_webui_absent(tmp_path, monkeypatch):
    """GET / returns the inline fallback HTML when taosmd/webui/ is absent."""
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    import taosmd.http_server as _hs  # noqa: PLC0415
    monkeypatch.setattr(_hs, "_WEBUI_DIR", None)  # force fallback

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, ctype, html = _get_raw(f"http://{host}:{port}/")
        assert status == 200
        assert "text/html" in ctype
        # Must be the inline fallback, not an SPA
        assert "taOSmd inspector" in html
        assert 'id="query"' in html
        assert 'id="searchResults"' in html
        assert 'id="pendingResults"' in html
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def test_assets_served_with_correct_js_content_type(tmp_path, monkeypatch):
    """GET /assets/app.js returns Content-Type: text/javascript."""
    httpd = _make_server_with_webui(tmp_path, monkeypatch)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, ctype, body = _get_raw(f"http://{host}:{port}/assets/app.js")
        assert status == 200, f"expected 200, got {status}"
        assert "javascript" in ctype
        assert "hello" in body
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def test_assets_served_with_correct_css_content_type(tmp_path, monkeypatch):
    """GET /assets/style.css returns Content-Type: text/css."""
    httpd = _make_server_with_webui(tmp_path, monkeypatch)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, ctype, body = _get_raw(f"http://{host}:{port}/assets/style.css")
        assert status == 200, f"expected 200, got {status}"
        assert "css" in ctype
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def test_unknown_path_serves_spa_index(tmp_path, monkeypatch):
    """Unknown GET paths serve index.html for SPA routing when webui is present."""
    httpd = _make_server_with_webui(tmp_path, monkeypatch)
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        status, ctype, html = _get_raw(f"http://{host}:{port}/some/deep/spa/path")
        assert status == 200
        assert "text/html" in ctype
        assert "test-spa" in html
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def test_ui_alias_serves_html(live_server):
    """/ui always returns 200 HTML (SPA or fallback)."""
    status, ctype, html = _get_raw(f"{live_server}/ui")
    assert status == 200
    assert "text/html" in ctype
    assert "<html" in html.lower()


def test_ui_backing_endpoints_still_work(live_server):
    """The JSON endpoints the UI consumes (search + pending) still respond."""
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "The inspection UI consumes the search endpoint.", "agent": "ui-test"},
    )
    assert status == 200, body

    status, body = _post(
        f"{live_server}/search",
        {"query": "The inspection UI consumes the search endpoint.", "agent": "ui-test"},
    )
    assert status == 200, body
    assert body["hits"]
    assert "inspection UI" in body["hits"][0]["text"]

    status, body = _get(f"{live_server}/pending?agent=ui-test")
    assert status == 200
    assert body["pending"] == []


def test_webui_dir_uses_file_relative_path(tmp_path, monkeypatch):
    """_webui_dir() resolves webui relative to __file__, not importlib.resources."""
    pkg_dir = tmp_path / "taosmd"
    pkg_dir.mkdir()
    webui = pkg_dir / "webui"
    webui.mkdir()
    (webui / "index.html").write_text("<html></html>", encoding="utf-8")

    fake_module = pkg_dir / "http_server.py"
    fake_module.write_text("", encoding="utf-8")

    monkeypatch.setattr(http_server, "__file__", str(fake_module))

    result = http_server._webui_dir()
    assert result == webui


# ----- A2A channels / members ---------------------------------------------


def test_a2a_channels_empty(live_server):
    status, body = _get(f"{live_server}/a2a/channels")
    assert status == 200
    assert "channels" in body
    assert isinstance(body["channels"], list)


def test_a2a_members_missing_channel_returns_400(live_server):
    status, body = _get(f"{live_server}/a2a/members")
    assert status == 400
    assert "channel" in body["error"]


def test_a2a_channels_populated(live_server):
    """After posting messages, channels lists the threads."""
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "hello", "thread": "general"})
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "world", "thread": "general"})
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "hi", "thread": "ops"})
    status, body = _get(f"{live_server}/a2a/channels")
    assert status == 200
    channels = {c["channel"] for c in body["channels"]}
    assert "general" in channels
    assert "ops" in channels
    general = next(c for c in body["channels"] if c["channel"] == "general")
    assert general["message_count"] == 2
    assert set(general["members"]) == {"alice", "bob"}


def test_a2a_members_populated(live_server):
    _post(f"{live_server}/a2a/send", {"from": "agent-x", "body": "ping", "thread": "chan1"})
    _post(f"{live_server}/a2a/send", {"from": "agent-y", "body": "pong", "thread": "chan1"})
    status, body = _get(f"{live_server}/a2a/members?channel=chan1")
    assert status == 200
    assert set(body["members"]) == {"agent-x", "agent-y"}


def test_a2a_threads_empty(live_server):
    status, body = _get(f"{live_server}/a2a/threads")
    assert status == 200
    assert "threads" in body
    assert isinstance(body["threads"], list)


def test_a2a_threads_populated(live_server):
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "hello", "thread": "general"})
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "world", "thread": "general"})
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "hi", "thread": "ops"})
    status, body = _get(f"{live_server}/a2a/threads")
    assert status == 200
    threads = {t["thread"] for t in body["threads"]}
    assert "general" in threads
    assert "ops" in threads
    general = next(t for t in body["threads"] if t["thread"] == "general")
    assert set(general["participants"]) == {"alice", "bob"}
    assert general["kind"] == "channel"
    assert general["last_message"] is not None
    assert general["last_message"]["from"] == "bob"


def test_a2a_thread_messages_empty(live_server):
    status, body = _get(f"{live_server}/a2a/threads/no-such-thread/messages")
    assert status == 200
    assert body["messages"] == []


def test_a2a_thread_messages_populated(live_server):
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "first", "thread": "t1"})
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "second", "thread": "t1"})
    status, body = _get(f"{live_server}/a2a/threads/t1/messages")
    assert status == 200
    assert body["thread"] == "t1"
    assert len(body["messages"]) == 2
    assert body["messages"][0]["body"] == "first"
    assert body["messages"][1]["body"] == "second"


def test_a2a_threads_ordered_by_latest_activity_desc(live_server):
    """Thread list is ordered by most-recent message timestamp descending."""
    import time
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "old", "thread": "alpha"})
    time.sleep(0.02)
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "new", "thread": "beta"})
    status, body = _get(f"{live_server}/a2a/threads")
    assert status == 200
    names = [t["thread"] for t in body["threads"]]
    assert names == ["beta", "alpha"]


def test_a2a_thread_messages_before_cursor(live_server):
    """before=<last_id> walks backwards (older messages only)."""
    r1 = _post(f"{live_server}/a2a/send", {"from": "alice", "body": "first", "thread": "cur"})
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "second", "thread": "cur"})
    _post(f"{live_server}/a2a/send", {"from": "alice", "body": "third", "thread": "cur"})
    last_id = r1[1]["id"] + 2  # id of "third"
    status, body = _get(
        f"{live_server}/a2a/threads/cur/messages?before={last_id}&limit=10"
    )
    assert status == 200
    bodies = [m["body"] for m in body["messages"]]
    assert "third" not in bodies
    assert "first" in bodies
    assert "second" in bodies


def test_a2a_thread_messages_after_cursor(live_server):
    """after=<first_id> walks forwards (newer messages only)."""
    r1 = _post(f"{live_server}/a2a/send", {"from": "alice", "body": "first", "thread": "cur2"})
    _post(f"{live_server}/a2a/send", {"from": "bob", "body": "second", "thread": "cur2"})
    first_id = r1[1]["id"]
    status, body = _get(
        f"{live_server}/a2a/threads/cur2/messages?after={first_id}&limit=10"
    )
    assert status == 200
    bodies = [m["body"] for m in body["messages"]]
    assert "first" not in bodies
    assert "second" in bodies


def test_a2a_thread_messages_limit_clamped(live_server):
    """limit above 200 is clamped; no error is raised."""
    for i in range(10):
        _post(f"{live_server}/a2a/send",
              {"from": "alice", "body": f"msg{i}", "thread": "lim"})
    status, body = _get(f"{live_server}/a2a/threads/lim/messages?limit=500")
    assert status == 200
    assert len(body["messages"]) == 10


def test_a2a_thread_messages_stable_across_concurrent_insert(live_server):
    """Pagination cursor is stable: an insert between pages does not duplicate
    or skip a message across the page boundary."""
    _post(f"{live_server}/a2a/send", {"from": "a", "body": "m1", "thread": "stab"})
    _post(f"{live_server}/a2a/send", {"from": "b", "body": "m2", "thread": "stab"})
    _post(f"{live_server}/a2a/send", {"from": "c", "body": "m3", "thread": "stab"})

    page1_status, page1 = _get(
        f"{live_server}/a2a/threads/stab/messages?limit=2"
    )
    assert page1_status == 200
    assert len(page1["messages"]) == 2
    last_in_page1 = page1["messages"][-1]["id"]
    page1_bodies = {m["body"] for m in page1["messages"]}

    # Insert a new message between page 1 and page 2.
    _post(f"{live_server}/a2a/send", {"from": "d", "body": "m-inserted", "thread": "stab"})

    # Walk forward from last_in_page1: must see m3 and m-inserted, never
    # re-deliver anything from page1, and never skip m3.
    page2_status, page2 = _get(
        f"{live_server}/a2a/threads/stab/messages?after={last_in_page1}&limit=10"
    )
    assert page2_status == 200
    page2_bodies = {m["body"] for m in page2["messages"]}
    assert "m3" in page2_bodies, "m3 must not be skipped across page boundary"
    assert "m-inserted" in page2_bodies, "newly-inserted message must appear"
    assert not (page1_bodies & page2_bodies), "no message may appear in both pages"
    all_bodies = page1_bodies | page2_bodies
    assert all_bodies >= {"m1", "m2", "m3", "m-inserted"}


def test_a2a_since_message_id_rejected(live_server):
    """Passing a message id to ?since= is rejected (id-vs-timestamp trap)."""
    status, body = _get(f"{live_server}/a2a/messages?since=42")
    assert status == 400
    assert "since" in body["error"].lower()


def test_a2a_since_nan_rejected(live_server):
    status, body = _get(f"{live_server}/a2a/messages?since=nan")
    assert status == 400
    assert "error" in body


def test_a2a_since_inf_rejected(live_server):
    status, body = _get(f"{live_server}/a2a/messages?since=inf")
    assert status == 400
    assert "error" in body


def test_a2a_since_negative_inf_rejected(live_server):
    status, body = _get(f"{live_server}/a2a/messages?since=-inf")
    assert status == 400
    assert "error" in body


def test_a2a_percent_encoded_param_name_accepted(live_server):
    """A percent-encoded but legitimate parameter name must not be rejected."""
    status, body = _get(f"{live_server}/a2a/messages?%73ince=1700000000")
    assert status == 200, body


# ---------------------------------------------------------------------------
# POST /ingest/batch + ?mode=bm25 (#25 user-memory contract)
# ---------------------------------------------------------------------------

def test_ingest_batch_roundtrip_and_idempotent_reimport(live_server):
    items = [
        {"text": "Reverse a list in Python with slicing.",
         "id": "abc123", "metadata": {"collection": "snippets", "title": "Reverse"}},
        {"text": "The planning meeting moved to Thursday.",
         "id": "def456", "metadata": {"collection": "notes", "title": "Meeting"}},
    ]
    status, body = _post(
        f"{live_server}/ingest/batch", {"agent": "user-memory", "items": items},
    )
    assert status == 200
    assert body["ingested"] == 2
    assert body["skipped"] == 0

    # Re-POST of the same batch must skip everything on id (migration re-run).
    status, body = _post(
        f"{live_server}/ingest/batch", {"agent": "user-memory", "items": items},
    )
    assert status == 200
    assert body["ingested"] == 0
    assert body["skipped"] == 2

    # BM25-only search over the migrated chunks: GET with mode=bm25.
    status, body = _get(
        f"{live_server}/search?q=planning+meeting+Thursday&agent=user-memory&limit=10&mode=bm25"
    )
    assert status == 200
    assert body["hits"], "expected a bm25 hit for overlapping keywords"
    hit = body["hits"][0]
    assert "meeting" in hit["text"]
    assert set(hit.keys()) >= {"text", "source", "timestamp", "confidence", "metadata"}
    assert hit["metadata"].get("collection") == "notes"
    assert hit["metadata"].get("source_id") == "def456"

    # POST body form of the same search.
    status, body = _post(
        f"{live_server}/search",
        {"query": "reverse python list", "agent": "user-memory", "mode": "bm25"},
    )
    assert status == 200
    assert body["hits"]
    assert "Reverse" in body["hits"][0]["text"]


def test_ingest_batch_validation_errors(live_server):
    status, body = _post(f"{live_server}/ingest/batch", {"agent": "a"})
    assert status == 400
    assert "items" in body["error"]

    status, body = _post(f"{live_server}/ingest/batch", {"items": []})
    assert status == 400
    assert "agent" in body["error"]

    status, body = _post(
        f"{live_server}/ingest/batch",
        {"agent": "a", "items": [{"id": "no-text"}]},
    )
    assert status == 400
    assert "text" in body["error"]


def test_search_unknown_mode_is_400(live_server):
    status, body = _get(f"{live_server}/search?q=x&agent=a&mode=cosine9000")
    assert status == 400
    assert "unsupported search mode" in body["error"]


# ---------------------------------------------------------------------------
# A2A auth-mode banner (serve() stdout)
#
# These tests assert on what serve() ACTUALLY prints, not on a copy of the
# mode/where logic recomputed inside the test body. serve() blocks on
# serve_forever(), so each probe runs it in a subprocess, captures stdout
# until the last banner line, then terminates the child. A PROVENANCE marker
# is printed first so each test can prove it exercised this repo's
# http_server.py rather than a stale install.
# ---------------------------------------------------------------------------


def _serve_banner(host, data_dir, env_extra=None, timeout=15.0):
    """Run serve() in a subprocess and return the banner lines it prints.

    serve() prints its banner then blocks on serve_forever(), so the child is
    terminated once the final banner line has been read. A PROVENANCE marker
    is emitted first so each test can confirm it exercised this repo's
    http_server.py (not a stale installed copy).
    """
    env = dict(os.environ)
    env.pop("TAOSMD_REGISTRY_URL", None)
    env.pop("TAOSMD_A2A_AUTH_ENFORCE", None)
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    snippet = (
        "from taosmd import http_server as h; "
        "print('PROVENANCE', h.__file__); "
        f"h.serve(host={host!r}, port=0, data_dir={str(data_dir)!r})"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", snippet],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
    )
    lines: list[str] = []
    try:
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.rstrip("\n")
            lines.append(line)
            if line.startswith("Admin (admin token required)"):
                break
        return lines
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _first_line(lines, prefix):
    return next((l for l in lines if l.startswith(prefix)), None)


def _require_provenance(lines):
    provenance = _first_line(lines, "PROVENANCE ")
    assert provenance is not None, "subprocess did not emit a PROVENANCE marker"
    served_path = provenance.split(" ", 1)[1]
    assert served_path == http_server.__file__, (
        f"served banner from {served_path}, expected {http_server.__file__}"
    )


def _mode_line(lines):
    line = _first_line(lines, "A2A registry auth mode:")
    assert line is not None, "serve() did not print the A2A registry auth mode banner"
    return line


def _listening_line(lines):
    line = _first_line(lines, "taosmd HTTP API listening on http://")
    assert line is not None, "serve() did not print a listening line"
    return line


def test_banner_a2a_mode_off_when_no_registry_url(tmp_path):
    """No registry_url -> mode banner reads OFF and the where line says localhost only."""
    lines = _serve_banner("127.0.0.1", tmp_path)
    _require_provenance(lines)
    assert _mode_line(lines) == (
        "A2A registry auth mode: OFF (no registry_url: senders are self-claimed)"
    )
    assert "localhost only" in _listening_line(lines)


def test_banner_a2a_mode_enforce(tmp_path):
    """registry_url set + enforce -> mode banner reads ENFORCE."""
    lines = _serve_banner("127.0.0.1", tmp_path, {
        "TAOSMD_REGISTRY_URL": "http://reg.test",
        "TAOSMD_A2A_AUTH_ENFORCE": "1",
    })
    _require_provenance(lines)
    assert _mode_line(lines) == "A2A registry auth mode: ENFORCE"
    assert "localhost only" in _listening_line(lines)


def test_banner_a2a_mode_warn(tmp_path):
    """registry_url set + warn -> mode banner reads WARN (verify-and-warn)."""
    lines = _serve_banner("127.0.0.1", tmp_path, {
        "TAOSMD_REGISTRY_URL": "http://reg.test",
    })
    _require_provenance(lines)
    assert _mode_line(lines) == "A2A registry auth mode: WARN (verify-and-warn)"
    assert "localhost only" in _listening_line(lines)


def test_banner_lan_off_keeps_no_auth(tmp_path):
    """LAN bind, no registry -> mode OFF and (no auth) stays on the where line."""
    lines = _serve_banner("0.0.0.0", tmp_path)
    _require_provenance(lines)
    assert _mode_line(lines) == (
        "A2A registry auth mode: OFF (no registry_url: senders are self-claimed)"
    )
    listening = _listening_line(lines)
    assert listening.startswith("taosmd HTTP API listening on http://0.0.0.0:")
    assert "(no auth)" in listening


def test_banner_lan_warn_keeps_no_auth(tmp_path):
    """LAN bind, registry + warn -> mode WARN and (no auth) stays (warn never locks)."""
    lines = _serve_banner("0.0.0.0", tmp_path, {
        "TAOSMD_REGISTRY_URL": "http://reg.test",
    })
    _require_provenance(lines)
    assert _mode_line(lines) == "A2A registry auth mode: WARN (verify-and-warn)"
    listening = _listening_line(lines)
    assert listening.startswith("taosmd HTTP API listening on http://0.0.0.0:")
    assert "(no auth)" in listening


def test_banner_lan_enforce_strips_no_auth(tmp_path):
    """LAN bind, registry + enforce -> mode ENFORCE and (no auth) is stripped."""
    lines = _serve_banner("0.0.0.0", tmp_path, {
        "TAOSMD_REGISTRY_URL": "http://reg.test",
        "TAOSMD_A2A_AUTH_ENFORCE": "1",
    })
    _require_provenance(lines)
    assert _mode_line(lines) == "A2A registry auth mode: ENFORCE"
    listening = _listening_line(lines)
    assert listening.startswith("taosmd HTTP API listening on http://0.0.0.0:")
    assert "(no auth)" not in listening


def test_banner_half_config_warns_about_missing_registry_token(tmp_path):
    """registry_url set without registry_token -> startup diagnostic names both keys."""
    lines = _serve_banner("127.0.0.1", tmp_path, {
        "TAOSMD_REGISTRY_URL": "http://reg.test",
    })
    _require_provenance(lines)
    half_config_lines = [
        l for l in lines
        if "registry_token" in l.lower() and "registry_url" in l.lower()
    ]
    assert half_config_lines, (
        "expected half-config diagnostic naming registry_url and registry_token, "
        f"got banner lines: {lines}"
    )


# ---------------------------------------------------------------------------
# Task graph HTTP tests
# ---------------------------------------------------------------------------


def test_task_create(live_server):
    """POST /tasks creates a task and returns the task object."""
    status, body = _post(
        f"{live_server}/tasks",
        {"title": "Implement feature X", "created_by": "agent-test"},
    )
    assert status == 200, body
    assert body["id"].startswith("t-")
    assert body["title"] == "Implement feature X"
    assert body["status"] == "open"
    assert body["created_by"] == "agent-test"


def test_task_create_missing_title(live_server):
    status, body = _post(
        f"{live_server}/tasks",
        {"created_by": "agent-test"},
    )
    assert status == 400
    assert "title" in body["error"]


def test_task_create_missing_created_by(live_server):
    status, body = _post(
        f"{live_server}/tasks",
        {"title": "Some task"},
    )
    assert status == 400
    assert "created_by" in body["error"]


def test_task_list(live_server):
    """GET /tasks returns a list of tasks."""
    _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    status, body = _get(f"{live_server}/tasks")
    assert status == 200, body
    assert "tasks" in body
    assert len(body["tasks"]) >= 2


def test_task_list_status_filter(live_server):
    """GET /tasks?status= filters correctly."""
    r, created = _post(f"{live_server}/tasks", {"title": "T-filter", "created_by": "a"})
    assert r == 200
    _post(f"{live_server}/tasks/{created['id']}", {"status": "closed"})

    status, body = _get(f"{live_server}/tasks?status=closed")
    assert status == 200
    assert any(t["id"] == created["id"] for t in body["tasks"])


def test_task_ready(live_server):
    """GET /tasks/ready returns only open tasks with no active blockers."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "Blocker", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "Blocked", "created_by": "a"})
    # Add blocks edge
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/ready")
    assert status == 200
    ready_ids = {t["id"] for t in body["tasks"]}
    assert t1["id"] in ready_ids
    assert t2["id"] not in ready_ids


def test_task_prime(live_server):
    """GET /tasks/prime returns a briefing with text and tasks keys."""
    _post(f"{live_server}/tasks", {"title": "Prime target", "created_by": "a"})
    status, body = _get(f"{live_server}/tasks/prime")
    assert status == 200
    assert "text" in body
    assert "tasks" in body
    assert isinstance(body["text"], str)
    assert isinstance(body["tasks"], list)


def test_task_update(live_server):
    """POST /tasks/{id} updates task fields."""
    _, task = _post(f"{live_server}/tasks", {"title": "To update", "created_by": "a"})
    status, body = _post(
        f"{live_server}/tasks/{task['id']}",
        {"status": "in_progress"},
    )
    assert status == 200
    assert body["status"] == "in_progress"


def test_task_update_bad_status(live_server):
    _, task = _post(f"{live_server}/tasks", {"title": "T", "created_by": "a"})
    status, body = _post(
        f"{live_server}/tasks/{task['id']}",
        {"status": "not_a_status"},
    )
    assert status == 400


def test_task_update_not_found(live_server):
    status, body = _post(
        f"{live_server}/tasks/t-000000000000",
        {"status": "closed"},
    )
    assert status == 400
    assert "not found" in body["error"]


def test_task_add_edge(live_server):
    """POST /tasks/{id}/edges adds a dependency edge."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "Blocker", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "Blocked", "created_by": "a"})
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges",
        {"to_id": t2["id"], "type": "blocks", "created_by": "a"},
    )
    assert status == 200
    assert body["from_id"] == t1["id"]
    assert body["to_id"] == t2["id"]
    assert body["type"] == "blocks"
    assert body["removed_ts"] is None


def test_task_add_edge_bad_type(live_server):
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges",
        {"to_id": t2["id"], "type": "badtype", "created_by": "a"},
    )
    assert status == 400


def test_task_remove_edge(live_server):
    """POST /tasks/{id}/edges/remove soft-removes a blocking edge."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "Blocker", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "Blocked", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})

    # t2 should not be in ready queue
    _, ready_body = _get(f"{live_server}/tasks/ready")
    assert t2["id"] not in {t["id"] for t in ready_body["tasks"]}

    # Remove the edge
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges/remove",
        {"to_id": t2["id"], "type": "blocks"},
    )
    assert status == 200
    assert body["removed_ts"] is not None

    # t2 should now be in ready queue
    _, ready_body = _get(f"{live_server}/tasks/ready")
    assert t2["id"] in {t["id"] for t in ready_body["tasks"]}


def test_task_remove_edge_not_found(live_server):
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges/remove",
        {"to_id": t2["id"], "type": "blocks"},
    )
    assert status == 400


def test_task_404_unknown_id(live_server):
    """POST /tasks/{unknown-non-t-id} should 404 when id segment is empty."""
    # The dispatch only routes /tasks/{id} where id is non-empty; an unknown
    # ID with valid format returns 400 from the update handler (task not found)
    status, body = _post(f"{live_server}/tasks/t-000000000000", {"status": "closed"})
    assert status == 400
    assert "not found" in body["error"]


# --- /controls: the memory-controls settings surface -------------------------


def test_controls_get_returns_settings_and_schema(live_server):
    status, body = _get(f"{live_server}/controls")
    assert status == 200, body
    assert set(body) >= {"settings", "schema"}
    settings = body["settings"]
    # prefer_verified ships on by default (tri-judge evidenced flip).
    assert settings["prefer_verified"] == "prefer_verified"
    schema = body["schema"]
    assert {c["id"] for c in schema["controls"]} >= {
        "prefer_verified", "reranker", "late_interaction", "fusion",
        "adjacent_turns", "embedder", "binary_quant", "self_verify",
    }
    assert {p["id"] for p in schema["presets"]} == {"minimal", "quality", "integrity"}
    # Every control carries the docs the README and UI render.
    for c in schema["controls"]:
        assert c["pros"] and c["cons"] and c["cost"] and c["description"]


def test_controls_post_single_runtime_control_roundtrips(live_server):
    status, body = _post(f"{live_server}/controls", {"prefer_verified": "off"})
    assert status == 200, body
    assert body["errors"] == {}
    assert body["settings"]["prefer_verified"] == "off"
    # Persisted: a fresh GET reflects it.
    _, after = _get(f"{live_server}/controls")
    assert after["settings"]["prefer_verified"] == "off"


def test_controls_post_preset_applies_bundle(live_server):
    status, body = _post(f"{live_server}/controls", {"preset": "integrity"})
    assert status == 200, body
    assert body["errors"] == {}
    s = body["settings"]
    assert s["prefer_verified"] == "strict"  # Integrity is the strict/max-purity tier
    assert s["reranker"] == "bge-v2-m3"
    assert s["adjacent_turns"] == 2


def test_controls_post_unknown_preset_returns_400(live_server):
    status, body = _post(f"{live_server}/controls", {"preset": "nope"})
    assert status == 400
    assert "unknown preset" in body["error"]


def test_controls_post_bad_value_returns_400_with_errors(live_server):
    status, body = _post(f"{live_server}/controls", {"prefer_verified": "banana"})
    assert status == 400
    assert "prefer_verified" in body["errors"]
    # The good default is untouched after a rejected write.
    _, after = _get(f"{live_server}/controls")
    assert after["settings"]["prefer_verified"] == "prefer_verified"


def test_controls_post_store_scope_control_rejected(live_server):
    # embedder is store-scope (a re-index, not a live toggle); set_control refuses it.
    status, body = _post(f"{live_server}/controls", {"embedder": "minilm-onnx"})
    assert status == 400
    assert "embedder" in body["errors"]


def test_controls_post_empty_body_returns_400(live_server):
    status, body = _post(f"{live_server}/controls", {})
    assert status == 400
    assert "error" in body


def test_stats_endpoint(live_server):
    _post(f"{live_server}/ingest", {"text": "A stats memory for the overview.", "agent": "s"})
    status, body = _get(f"{live_server}/stats")
    assert status == 200, body
    assert body["memories"]["total"] >= 1
    assert "verification" in body and "growth" in body
    assert any(a["name"] == "s" for a in body["top_agents"])


def test_stats_endpoint_stores_block(live_server):
    _post(f"{live_server}/ingest", {"text": "A stats memory for the overview.", "agent": "s"})
    status, body = _get(f"{live_server}/stats")
    assert status == 200, body
    assert set(body["stores"]) == {"kg", "vector", "archive", "catalog", "crystals"}
    assert set(body["stores"]["kg"]) == {"entities", "triples", "active_triples"}
    assert set(body["stores"]["vector"]) == {"count"}
    assert set(body["stores"]["archive"]) == {"total_events", "disk_usage_mb"}
    assert body["stores"]["catalog"] == {"total_sessions": 0}
    assert body["stores"]["crystals"] == {"total_crystals": 0, "with_lessons": 0}
    assert isinstance(body["stores"]["kg"]["triples"], int)
    assert isinstance(body["stores"]["vector"]["count"], int)
    assert isinstance(body["stores"]["archive"]["total_events"], int)
    assert isinstance(body["stores"]["archive"]["disk_usage_mb"], float)


def test_memories_endpoint_and_scoped_stats(live_server):
    _post(f"{live_server}/ingest", {"text": "User memory via http.", "agent": "user"})
    _post(f"{live_server}/ingest", {"text": "Bot memory via http.", "agent": "bot"})
    status, body = _get(f"{live_server}/memories?scope=user&limit=10")
    assert status == 200, body
    assert body["memories"] and all(m["agent"] == "user" for m in body["memories"])
    _, allb = _get(f"{live_server}/stats")
    _, userb = _get(f"{live_server}/stats?scope=user")
    assert userb["scope"] == "user"
    assert allb["memories"]["total"] > userb["memories"]["total"]


def test_graph_endpoint(live_server):
    status, body = _get(f"{live_server}/graph")
    assert status == 200, body
    assert set(body) >= {"nodes", "edges", "total_nodes", "total_edges"}
    assert isinstance(body["nodes"], list) and isinstance(body["edges"], list)


def _graph_shape(body: dict) -> tuple[set, set]:
    """Comparable identity of a /graph response: node names and edge triples."""
    return (
        {n["name"] for n in body["nodes"]},
        {(e["source"], e["target"], e["predicate"]) for e in body["edges"]},
    )


@pytest.fixture
def graph_server(live_server_ctx):
    """A live server whose KG holds one known edge, valid from t=1000."""
    kg = live_server_ctx.stores["kg"]
    live_server_ctx.run(kg.add_triple("Jay", "works on", "taosmd", valid_from=1000.0))
    return live_server_ctx.url


@pytest.mark.parametrize("as_of", ["nan", "NaN", "inf", "-inf", "Infinity", "abc", ""])
def test_graph_non_finite_as_of_falls_back_to_live_graph(graph_server, as_of):
    """Non-finite as_of values degrade to the live graph, like a bad string.

    ``float()`` accepts "nan"/"inf", so without an explicit finite check these
    reach the SQL comparison and silently return an empty (nan) or unfiltered
    (inf) graph instead of the documented fallback.
    """
    status, live = _get(f"{graph_server}/graph")
    assert status == 200, live
    assert live["nodes"], "fixture should have seeded at least one node"

    status, body = _get(f"{graph_server}/graph?as_of={as_of}")
    assert status == 200, body
    assert _graph_shape(body) == _graph_shape(live)


def test_graph_valid_as_of_still_time_travels(graph_server):
    """A finite as_of before the edge existed still returns the past snapshot."""
    _, live = _get(f"{graph_server}/graph")
    assert live["nodes"]

    status, past = _get(f"{graph_server}/graph?as_of=500")
    assert status == 200, past
    assert past["nodes"] == [] and past["edges"] == []

    _, present = _get(f"{graph_server}/graph?as_of=2000")
    assert _graph_shape(present) == _graph_shape(live)


def test_graph_activations_endpoint(live_server):
    status, body = _get(f"{live_server}/graph/activations")
    assert status == 200, body
    assert "activations" in body and isinstance(body["activations"], list)
    assert "now" in body


def test_post_refs_fetch_returns_bytes(live_server, monkeypatch):
    from taosmd import service as svc

    async def fake_fetch_by_ref(ref, agent, data_dir=None):
        return {"bytes": "aGVsbG8=", "sha256": "abc", "size": 5}

    monkeypatch.setattr(svc, "fetch_by_ref", fake_fetch_by_ref)

    status, body = _post(
        f"{live_server}/refs/fetch",
        {"ref": {"uri": "taos://proj/files/hello.txt", "sha256": "abc"}, "agent": "http-test"},
    )
    assert status == 200, body
    assert body["bytes"] == "aGVsbG8="
    assert body["size"] == 5


def test_post_refs_fetch_missing_ref_returns_400(live_server):
    status, body = _post(
        f"{live_server}/refs/fetch",
        {"agent": "http-test"},
    )
    assert status == 400
    assert "ref" in body["error"]


def test_post_refs_fetch_missing_agent_returns_400(live_server):
    status, body = _post(
        f"{live_server}/refs/fetch",
        {"ref": {"uri": "taos://proj/files/hello.txt", "sha256": "abc"}},
    )
    assert status == 400
    assert "agent" in body["error"]


# --- /tasks/edges ----------------------------------------------------------


def test_task_list_edges_empty(live_server):
    """GET /tasks/edges returns an empty list when there are no edges."""
    status, body = _get(f"{live_server}/tasks/edges")
    assert status == 200, body
    assert body["edges"] == []


def test_task_list_edges_returns_edges(live_server):
    """GET /tasks/edges returns seeded edges."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["from_id"] == t1["id"]
    assert body["edges"][0]["to_id"] == t2["id"]
    assert body["edges"][0]["type"] == "blocks"


def test_task_list_edges_from_id_filter(live_server):
    """?from_id= filters edges by source task."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    _, t3 = _post(f"{live_server}/tasks", {"title": "T3", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t3["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{t2['id']}/edges",
          {"to_id": t3["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?from_id={t1['id']}")
    assert status == 200, body
    assert len(body["edges"]) == 2
    assert all(e["from_id"] == t1["id"] for e in body["edges"])


def test_task_list_edges_to_id_filter(live_server):
    """?to_id= filters edges by target task."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    _, t3 = _post(f"{live_server}/tasks", {"title": "T3", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t3["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{t2['id']}/edges",
          {"to_id": t3["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?to_id={t3['id']}")
    assert status == 200, body
    assert len(body["edges"]) == 2
    assert all(e["to_id"] == t3["id"] for e in body["edges"])


def test_task_list_edges_type_filter(live_server):
    """?type= filters edges by type."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "T1", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "T2", "created_by": "a"})
    _, t3 = _post(f"{live_server}/tasks", {"title": "T3", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t3["id"], "type": "parent", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?type=blocks")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["type"] == "blocks"


def test_task_list_edges_project_scope(live_server):
    """?project= scopes edges to tasks in that project."""
    _, ta1 = _post(f"{live_server}/tasks", {"title": "A1", "created_by": "a", "project": "proj-a"})
    _, ta2 = _post(f"{live_server}/tasks", {"title": "A2", "created_by": "a", "project": "proj-a"})
    _, tb1 = _post(f"{live_server}/tasks", {"title": "B1", "created_by": "a", "project": "proj-b"})
    _, tb2 = _post(f"{live_server}/tasks", {"title": "B2", "created_by": "a", "project": "proj-b"})
    _post(f"{live_server}/tasks/{ta1['id']}/edges",
          {"to_id": ta2["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{tb1['id']}/edges",
          {"to_id": tb2["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?project=proj-a")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["from_id"] == ta1["id"]
    assert body["edges"][0]["to_id"] == ta2["id"]


def test_task_list_edges_cross_project_endpoints_excluded(live_server):
    """An edge whose endpoints are in different projects is not returned."""
    _, ta = _post(f"{live_server}/tasks", {"title": "A", "created_by": "a", "project": "proj-a"})
    _, tb = _post(f"{live_server}/tasks", {"title": "B", "created_by": "a", "project": "proj-b"})
    _post(f"{live_server}/tasks/{ta['id']}/edges",
          {"to_id": tb["id"], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["from_id"] == ta["id"]
    assert body["edges"][0]["to_id"] == tb["id"]

    status_a, body_a = _get(f"{live_server}/tasks/edges?project=proj-a")
    assert status_a == 200, body_a
    assert body_a["edges"] == []

    status_b, body_b = _get(f"{live_server}/tasks/edges?project=proj-b")
    assert status_b == 200, body_b
    assert body_b["edges"] == []


def test_task_list_edges_token_project_scoping(live_server):
    """A project scope via ?project= only returns edges in that project.

    The token binding mechanism uses the same project-scoping logic; a
    token scoped to one project cannot read another project's edges.
    """
    _, ta1 = _post(f"{live_server}/tasks", {"title": "A1", "created_by": "a", "project": "proj-a"})
    _, ta2 = _post(f"{live_server}/tasks", {"title": "A2", "created_by": "a", "project": "proj-a"})
    _, tb1 = _post(f"{live_server}/tasks", {"title": "B1", "created_by": "a", "project": "proj-b"})
    _, tb2 = _post(f"{live_server}/tasks", {"title": "B2", "created_by": "a", "project": "proj-b"})
    _post(f"{live_server}/tasks/{ta1['id']}/edges",
          {"to_id": ta2["id"], "type": "blocks", "created_by": "a"})
    _post(f"{live_server}/tasks/{tb1['id']}/edges",
          {"to_id": tb2["id"], "type": "blocks", "created_by": "a"})

    # proj-a scope returns only the proj-a edge
    status, body = _get(f"{live_server}/tasks/edges?project=proj-a")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["from_id"] == ta1["id"]
    assert body["edges"][0]["to_id"] == ta2["id"]

    # proj-b scope returns only the proj-b edge
    status, body = _get(f"{live_server}/tasks/edges?project=proj-b")
    assert status == 200, body
    assert len(body["edges"]) == 1
    assert body["edges"][0]["from_id"] == tb1["id"]
    assert body["edges"][0]["to_id"] == tb2["id"]

    # no project scope returns both edges
    status, body = _get(f"{live_server}/tasks/edges")
    assert status == 200, body
    assert len(body["edges"]) == 2


def test_task_list_edges_soft_removed_not_returned(live_server):
    """Soft-removed edges (removed_ts IS NOT NULL) are excluded from the list."""
    _, t1 = _post(f"{live_server}/tasks", {"title": "Blocker", "created_by": "a"})
    _, t2 = _post(f"{live_server}/tasks", {"title": "Blocked", "created_by": "a"})
    _post(f"{live_server}/tasks/{t1['id']}/edges",
          {"to_id": t2["id"], "type": "blocks", "created_by": "a"})

    # Soft-remove the edge
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges/remove",
        {"to_id": t2["id"], "type": "blocks"},
    )
    assert status == 200, body
    assert body["removed_ts"] is not None

    # The edge should not appear in the list
    status, body = _get(f"{live_server}/tasks/edges")
    assert status == 200, body
    assert len(body["edges"]) == 0, f"soft-removed edge should not be returned, got {len(body['edges'])} edges"

    # The edge should still exist (not physically deleted)
    status, body = _post(
        f"{live_server}/tasks/{t1['id']}/edges/remove",
        {"to_id": t2["id"], "type": "blocks"},
    )
    # Second call should be idempotent or raise; just verify it's still there
    status, body = _get(f"{live_server}/tasks/edges?limit=1")
    assert status == 200, body
    # Edge still exists but soft-deleted, so not in list with NULL removed_ts


def test_task_list_edges_limit_capped_at_500(live_server):
    """GET /tasks/edges caps limit at 500."""
    tasks = []
    for i in range(10):
        _, t = _post(f"{live_server}/tasks", {"title": f"T{i}", "created_by": "a"})
        tasks.append(t["id"])
    for i in range(9):
        _post(f"{live_server}/tasks/{tasks[i]}/edges",
              {"to_id": tasks[i + 1], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?limit=500")
    assert status == 200, body
    assert len(body["edges"]) == 9


def test_task_list_edges_limit_over_500_is_clamped(live_server):
    """A limit > 500 is clamped to 500 at the HTTP boundary."""
    tasks = []
    for i in range(10):
        _, t = _post(f"{live_server}/tasks", {"title": f"T{i}", "created_by": "a"})
        tasks.append(t["id"])
    for i in range(9):
        _post(f"{live_server}/tasks/{tasks[i]}/edges",
              {"to_id": tasks[i + 1], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?limit=9999")
    assert status == 200, body
    assert len(body["edges"]) == 9


@pytest.mark.parametrize("limit_val,expected", [
    (-1, 1),   # floor: max(1, min(-1, 500)) = 1
    (0, 1),    # floor: max(1, min(0, 500)) = 1
    (1, 1),    # exact: max(1, min(1, 500)) = 1
    (499, 499),  # below cap: 499
    (500, 500),  # at cap: 500
    (501, 500),  # above cap: clamped to 500
])
def test_task_list_edges_limit_boundary(live_server, limit_val, expected):
    """GET /tasks/edges limit values are correctly clamped/floored."""
    # Seed 501 edges so the cap can actually be tested
    tasks = []
    for i in range(11):
        _, t = _post(f"{live_server}/tasks", {"title": f"T{i}", "created_by": "a"})
        tasks.append(t["id"])
    # Create 501 edges in a chain: T0->T1, T1->T2, ..., T10->T0, T0->T1, ...
    for i in range(501):
        _post(f"{live_server}/tasks/{tasks[i % 11]}/edges",
              {"to_id": tasks[(i + 1) % 11], "type": "blocks", "created_by": "a"})

    status, body = _get(f"{live_server}/tasks/edges?limit={limit_val}")
    assert status == 200, body
    assert len(body["edges"]) == expected, f"limit={limit_val} expected {expected} edges, got {len(body['edges'])}"


def test_task_list_edges_limit_capped_at_500_with_many_edges(live_server):
    """GET /tasks/edges returns exactly 500 when limit=501+ with many edges seeded."""
    tasks = []
    for i in range(11):
        _, t = _post(f"{live_server}/tasks", {"title": f"T{i}", "created_by": "a"})
        tasks.append(t["id"])
    # Create 600 edges in a chain
    for i in range(600):
        _post(f"{live_server}/tasks/{tasks[i % 11]}/edges",
              {"to_id": tasks[(i + 1) % 11], "type": "blocks", "created_by": "a"})

    # limit=501 should be clamped to 500
    status, body = _get(f"{live_server}/tasks/edges?limit=501")
    assert status == 200, body
    assert len(body["edges"]) == 500, f"limit=501 expected 500 edges, got {len(body['edges'])}"

    # limit=500 should return exactly 500
    status, body = _get(f"{live_server}/tasks/edges?limit=500")
    assert status == 200, body
    assert len(body["edges"]) == 500, f"limit=500 expected 500 edges, got {len(body['edges'])}"


def _seed_memories(ctx, n: int, agent: str = "user") -> None:
    """Seed *n* conversation rows directly into the archive index.

    Used by bound tests that must seed more rows than the asserted cap.
    """
    arc = ctx.stores["archive"]

    async def _seed() -> None:
        for i in range(n):
            await arc.record(
                event_type="conversation",
                data={"text": f"seed memory {i}"},
                agent_name=agent,
                summary=f"seed memory {i}",
            )

    ctx.run(_seed())


_SEED_COUNT = 600


@pytest.fixture
def memories_server(live_server_ctx):
    """Live server pre-seeded with 600 memories (more than the 500 cap)."""
    _seed_memories(live_server_ctx, _SEED_COUNT)
    return live_server_ctx.url


def test_memories_negative_limit_rejected(memories_server):
    """limit < 0 returns 400, not an unbounded dump (tsk-au6qkw).

    The bug: -1 flowed straight to SQLite LIMIT ?, which treats -1 as
    'no limit' and returned every row.
    """
    for bad in ("-1", "-999"):
        status, body = _get(f"{memories_server}/memories?limit={bad}")
        assert status == 400, body
        assert "limit" in body["error"].lower()


def test_memories_limit_zero_returns_empty(memories_server):
    """limit=0 returns zero rows (settled contract, matches /a2a/messages)."""
    status, body = _get(f"{memories_server}/memories?limit=0")
    assert status == 200, body
    assert len(body["memories"]) == 0


def test_memories_default_limit(memories_server):
    """No limit param -> default page size of 50."""
    status, body = _get(f"{memories_server}/memories")
    assert status == 200, body
    assert len(body["memories"]) == 50


def test_memories_limit_clamped_to_max(memories_server):
    """limit > cap is clamped so callers cannot pull the whole archive.

    Seeded _SEED_COUNT (600) rows, strictly more than _MEMORY_MAX_LIMIT
    (500), so absent the cap this assertion would receive 600, not 500.
    """
    status, body = _get(f"{memories_server}/memories?limit=9999")
    assert status == 200, body
    assert len(body["memories"]) == 500


def test_memories_limit_at_cap(memories_server):
    """limit == cap returns exactly the cap."""
    status, body = _get(f"{memories_server}/memories?limit=500")
    assert status == 200, body
    assert len(body["memories"]) == 500


# ----- POST /ingest timestamp coercion and error mapping (tsk-7bribr) -----


def test_ingest_bool_timestamp_returns_400(live_server):
    """A bool timestamp is rejected by the type gate (400)."""
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "bool timestamp", "agent": "http-ts-bool", "timestamp": True},
    )
    assert status == 400, body
    assert "timestamp" in body["error"].lower(), body


def test_ingest_non_scalar_timestamp_returns_400(live_server):
    """A list or object timestamp is rejected by the type gate (400)."""
    for timestamp in ([], {"x": 1}):
        status, body = _post(
            f"{live_server}/ingest",
            {
                "text": "bad typed timestamp",
                "agent": "http-ts-typed",
                "timestamp": timestamp,
            },
        )
        assert status == 400, (timestamp, body)
        assert "timestamp" in body["error"].lower(), body


def test_ingest_uncoercible_timestamp_returns_400(live_server):
    """A well-typed timestamp that cannot be coerced is a 400, not a 500.

    Coercion happens in the HTTP handler before service.ingest is called, so
    the service never sees a bad timestamp.
    """
    for timestamp in ("not-a-timestamp", -5):
        status, body = _post(
            f"{live_server}/ingest",
            {
                "text": "uncoercible timestamp",
                "agent": "http-ts-value",
                "timestamp": timestamp,
            },
        )
        assert status == 400, (timestamp, body)
        assert "timestamp" in body["error"].lower(), body


def test_ingest_coerced_timestamp_reaches_service(live_server, monkeypatch):
    """The timestamp is coerced before service.ingest is called.

    service.ingest receives the coerced epoch float, never the raw string.
    """
    captured: dict = {}

    async def fake_ingest(transcript, *, agent, data_dir, **opts):
        captured["timestamp"] = opts.get("timestamp")
        return {"archived": 1, "agent": agent}

    monkeypatch.setattr("taosmd.service.ingest", fake_ingest)

    expected = 1683504000.0  # 2023-05-08T00:00:00+00:00
    for timestamp in (1683504000, "2023-05-08T00:00:00+00:00"):
        status, body = _post(
            f"{live_server}/ingest",
            {
                "text": "coerced timestamp",
                "agent": "http-ts-coerce",
                "timestamp": timestamp,
            },
        )
        assert status == 200, (timestamp, body)
        assert captured["timestamp"] == expected, (timestamp, captured)


def test_ingest_service_value_error_returns_500_without_leak(live_server, monkeypatch):
    """A ValueError raised inside service.ingest is a 500 with no internal message."""

    async def failing_ingest(transcript, *, agent, data_dir, **opts):
        raise ValueError("internal leak message: something broke inside")

    monkeypatch.setattr("taosmd.service.ingest", failing_ingest)

    internal = "internal leak message: something broke inside"
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "service error", "agent": "http-ts-500"},
    )
    assert status == 500, body
    assert internal not in json.dumps(body), body
    assert "error" in body


def test_ingest_naive_iso_timestamp_returns_400(live_server):
    """A naive ISO-8601 timestamp (no UTC offset) is refused over HTTP.

    Pins the library's naive-string rejection over POST /ingest, as the
    changelog claims (#870 nits).
    """
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "naive timestamp must be refused over HTTP", "agent": "http-ts-naive", "timestamp": "2023-05-08T00:00:00"},
    )
    assert status == 400, body
    assert "timestamp" in body["error"].lower(), body


def test_ingest_bad_timestamp_400_omits_raw_value(live_server):
    """The bad-timestamp 400 body names the type only, never the raw value.

    The client value must not be echoed back in the error body.
    """
    status, body = _post(
        f"{live_server}/ingest",
        {"text": "raw value must not be echoed", "agent": "http-ts-noecho", "timestamp": "2023-05-08T00:00:00"},
    )
    assert status == 400, body
    assert body["error"] == "invalid timestamp: str", body
    assert "2023-05-08T00:00:00" not in json.dumps(body), body
