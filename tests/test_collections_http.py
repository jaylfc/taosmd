"""HTTP surface tests for collections.

Contract (docs/specs/codebase-indexing-collections-design.md + the Jul 19
decisions): POST /collections and POST /collections/{id}/index are
admin-token-gated (fail closed); list/get/link/unlink/grants and search are
data-plane. DELETE /collections/{id} archives (admin). Indexing is async:
202 then poll GET /collections/{id} until status is ready|error. Search
gains collection/collections params with per-agent grant enforcement.
"""
from __future__ import annotations
import hashlib

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import config as taosmd_config
from taosmd import http_server

_TOKEN = "test-admin-token-abc123"


def _patch_embedder(stores: dict) -> None:
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


def _req(method: str, url: str, payload=None, token: str | None = None):
    headers = {}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


@pytest.fixture
def source_dir(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    (d / "readme.md").write_text("# Widget\n\nThe widget frobnicates the sprocket.")
    (d / "guide.txt").write_text("Install with pip and enjoy.")
    return d


@pytest.fixture
def live_server(tmp_path, monkeypatch, source_dir):
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    monkeypatch.setenv("TAOSMD_TOKEN", _TOKEN)
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(data_dir))
    monkeypatch.delenv("TAOSMD_COLLECTIONS_ALLOWED_ROOTS", raising=False)
    taosmd_config.set_collections_allowed_roots(
        [str(source_dir)], data_dir=str(data_dir)
    )

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", str(data_dir), source_dir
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
def live_server_no_token(tmp_path, monkeypatch, source_dir):
    data_dir = tmp_path / "taosmd-data-nt"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    monkeypatch.delenv("TAOSMD_TOKEN", raising=False)
    monkeypatch.delenv("TAOSMD_ADMIN_TOKEN", raising=False)
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        httpd.service_loop.close()


def _create(base, source_dir, name="repo docs"):
    status, body = _req(
        "POST", f"{base}/collections",
        {"name": name, "kind": "docs", "source_path": str(source_dir)},
        token=_TOKEN,
    )
    assert status == 200, body
    return body["collection"]


def _wait_ready(base, cid, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, body = _req("GET", f"{base}/collections/{cid}", token=_TOKEN)
        assert status == 200
        if body["collection"]["status"] in ("ready", "error"):
            return body["collection"]
        time.sleep(0.05)
    raise AssertionError("collection never left 'indexing'")


# ---------------------------------------------------------------------------
# Admin gating
# ---------------------------------------------------------------------------

def test_create_fails_closed_without_any_token(live_server_no_token):
    status, body = _req(
        "POST", f"{live_server_no_token}/collections",
        {"name": "x", "kind": "docs", "source_path": "/tmp"},
    )
    assert status == 403


def test_create_requires_admin_token(live_server):
    base, _, source_dir = live_server
    status, _ = _req(
        "POST", f"{base}/collections",
        {"name": "x", "kind": "docs", "source_path": str(source_dir)},
    )
    assert status == 401
    status, _ = _req(
        "POST", f"{base}/collections",
        {"name": "x", "kind": "docs", "source_path": str(source_dir)},
        token="wrong-token",
    )
    assert status == 401


def test_index_requires_admin_token(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, _ = _req("POST", f"{base}/collections/{col['id']}/index")
    assert status == 401


def test_delete_requires_admin_token(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, _ = _req("DELETE", f"{base}/collections/{col['id']}")
    assert status == 401


# ---------------------------------------------------------------------------
# Create / list / get
# ---------------------------------------------------------------------------

def test_create_and_get(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    assert col["status"] == "created"
    assert col["kind"] == "docs"
    status, body = _req("GET", f"{base}/collections/{col['id']}", token=_TOKEN)
    assert status == 200
    assert body["collection"]["name"] == "repo docs"
    assert body["collection"]["embedder"] is None


def test_create_rejects_disallowed_path(live_server, tmp_path):
    base, _, _ = live_server
    outside = tmp_path / "definitely-elsewhere"
    outside.mkdir()
    status, body = _req(
        "POST", f"{base}/collections",
        {"name": "x", "kind": "docs", "source_path": str(outside)},
        token=_TOKEN,
    )
    assert status == 400
    assert "allowed root" in body["error"]


def test_get_unknown_404(live_server):
    base, _, _ = live_server
    status, _ = _req("GET", f"{base}/collections/col-000000000000", token=_TOKEN)
    assert status == 404


def test_list_and_project_filter(live_server):
    base, _, source_dir = live_server
    a = _create(base, source_dir, name="a")
    b = _create(base, source_dir, name="b")
    status, body = _req(
        "POST", f"{base}/collections/{a['id']}/link",
        {"type": "taos", "id": "prj-123"}, token=_TOKEN,
    )
    assert status == 200
    status, body = _req("GET", f"{base}/collections", token=_TOKEN)
    assert status == 200
    assert {c["id"] for c in body["collections"]} == {a["id"], b["id"]}
    status, body = _req("GET", f"{base}/collections?project=prj-123", token=_TOKEN)
    assert [c["id"] for c in body["collections"]] == [a["id"]]


# ---------------------------------------------------------------------------
# Link / unlink / grants
# ---------------------------------------------------------------------------

def test_link_unlink(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/link",
        {"type": "git", "id": "abc123def456"}, token=_TOKEN,
    )
    assert status == 200
    assert {"type": "git", "id": "abc123def456"} in body["collection"]["links"]
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/unlink",
        {"type": "git", "id": "abc123def456"}, token=_TOKEN,
    )
    assert status == 200
    assert body["collection"]["links"] == []


def test_link_bad_type_400(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, _ = _req(
        "POST", f"{base}/collections/{col['id']}/link",
        {"type": "jira", "id": "X-1"}, token=_TOKEN,
    )
    assert status == 400


def test_unlink_bad_type_400(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    _req(
        "POST", f"{base}/collections/{col['id']}/link",
        {"type": "taos", "id": "prj-123"}, token=_TOKEN,
    )
    status, _ = _req(
        "POST", f"{base}/collections/{col['id']}/unlink",
        {"type": "jira", "id": "prj-123"}, token=_TOKEN,
    )
    assert status == 400


def test_link_unlink_with_padded_id(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/link",
        {"type": "taos", "id": "  prj-123  "}, token=_TOKEN,
    )
    assert status == 200
    assert {"type": "taos", "id": "prj-123"} in body["collection"]["links"]
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/unlink",
        {"type": "taos", "id": "  prj-123  "}, token=_TOKEN,
    )
    assert status == 200
    assert body["collection"]["links"] == []


def test_grants_add_and_revoke(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": "dev"}, token=_TOKEN,
    )
    assert status == 200
    assert "dev" in body["collection"]["grants"]
    status, body = _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/dev", token=_TOKEN,
    )
    assert status == 200
    assert body["collection"]["grants"] == []


def test_revoke_reports_revoked_true_on_matching_grant(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": "dev"}, token=_TOKEN,
    )
    status, body = _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/dev", token=_TOKEN,
    )
    assert status == 200
    assert body["revoked"] is True
    assert body["collection"]["grants"] == []
    assert "revoked" not in body["collection"]


def test_revoke_reports_revoked_false_on_non_matching_grantee(live_server):
    """Revoking a grantee that holds no grant is idempotent: 200 with
    ``revoked`` False and the surviving grant still listed under ``grants``.

    A mis-cased grantee (``not-dev`` vs the granted ``dev``) deletes no row,
    so the endpoint must not report success to a caller that reads only the
    status.
    """
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": "dev"}, token=_TOKEN,
    )
    status, body = _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/not-dev", token=_TOKEN,
    )
    assert status == 200
    assert body["revoked"] is False
    assert body["collection"]["grants"] == ["dev"]
    assert "revoked" not in body["collection"]


@pytest.mark.parametrize("agent_id,question", [
    ("dev", "control: does a plain ASCII id survive the encode/decode round-trip unchanged?"),
    ("a b", "does a space survive percent-encoding and decoding?"),
    ("a+b", "does a plus survive?"),
    ("a/b", "does a slash survive?"),
    ("a\xe9", "does a non-ASCII byte (U+00E9) survive?"),
    ("a%b", "does a literal percent sign survive double-encoding?"),
    (" a", "does leading whitespace survive?"),
    ("a ", "does trailing whitespace survive?"),
])
def test_revoke_round_trip_hostile_agent_ids(live_server, agent_id, question):
    base, data_dir, source_dir = live_server
    col = _create(base, source_dir)

    status, _ = _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": agent_id}, token=_TOKEN,
    )
    assert status == 200, f"grant with {agent_id!r} should succeed, got {status}"

    from urllib.parse import quote
    encoded = quote(agent_id, safe="")
    status, _ = _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/{encoded}", token=_TOKEN,
    )
    assert status == 200, f"revoke with encoded {agent_id!r} should return 200, got {status}"

    from taosmd.collections import CollectionStore
    store = CollectionStore(data_dir)
    try:
        assert not store.has_grant(agent_id, col["id"]), (
            f"grant for {agent_id!r} should be gone after revoke; "
            f"control validates: {question}"
        )
    finally:
        store.close()


def test_revoke_rejects_whitespace_only_agent(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/%20%20", token=_TOKEN,
    )
    assert status == 400
    assert body == {"error": "'agent' (non-empty string) is required"}


@pytest.mark.parametrize("agent_id,question", [
    ("dev", "control: does a plain ASCII id survive the encode/decode round-trip unchanged?"),
    (" a", "does a leading-whitespace agent id round-trip through grant and revoke?"),
    ("a ", "does a trailing-whitespace agent id round-trip through grant and revoke?"),
    ("\t", "does an ASCII control (tab) get rejected by the HTTP-layer guard with the correct error message?"),
])
def test_grant_agent_normalisation(live_server, agent_id, question):
    base, data_dir, source_dir = live_server
    col = _create(base, source_dir)

    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": agent_id}, token=_TOKEN,
    )

    if agent_id == "\t":
        assert status == 400, f"grant with tab should return 400, got {status}"
        assert body == {"error": "'agent' (non-empty string) is required"}, (
            f"grant with tab should return the HTTP-layer error, got {body}"
        )
        return

    assert status == 200, f"grant with {agent_id!r} should succeed, got {status}"

    from urllib.parse import quote
    encoded = quote(agent_id, safe="")
    _req(
        "DELETE", f"{base}/collections/{col['id']}/grants/{encoded}", token=_TOKEN,
    )

    from taosmd.collections import CollectionStore
    store = CollectionStore(data_dir)
    try:
        assert not store.has_grant(agent_id, col["id"]), (
            f"grant for {agent_id!r} should be gone after revoke; {question}"
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Index (async, 202 + poll) and search integration
# ---------------------------------------------------------------------------

def test_index_flow_and_search_grant_enforcement(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req(
        "POST", f"{base}/collections/{col['id']}/index", token=_TOKEN,
    )
    assert status == 202
    assert body["status"] == "indexing"
    assert body["job"] == col["id"]

    ready = _wait_ready(base, col["id"])
    assert ready["status"] == "ready"
    assert ready["stats"]["files_indexed"] == 2
    assert ready["last_indexed"] is not None

    # No grant: the collection contributes nothing.
    status, body = _req(
        "POST", f"{base}/search",
        {"query": "widget frobnicates", "agent": "dev", "mode": "bm25",
         "collections": [col["id"]], "collections_only": True},
        token=_TOKEN,
    )
    assert status == 200
    assert body["hits"] == []

    status, _ = _req(
        "POST", f"{base}/collections/{col['id']}/grants",
        {"agent": "dev"}, token=_TOKEN,
    )
    assert status == 200
    status, body = _req(
        "POST", f"{base}/search",
        {"query": "widget frobnicates", "agent": "dev", "mode": "bm25",
         "collections": [col["id"]], "collections_only": True},
        token=_TOKEN,
    )
    assert status == 200
    assert body["hits"]
    top = body["hits"][0]
    assert top["metadata"]["file_path"] == "readme.md"
    assert top["metadata"]["collection_id"] == col["id"]

    # Singular form works too (GET-style single collection).
    status, body = _req(
        "POST", f"{base}/search",
        {"query": "widget frobnicates", "agent": "dev", "mode": "bm25",
         "collection": col["id"], "collections_only": True},
        token=_TOKEN,
    )
    assert status == 200
    assert body["hits"]


def test_index_409_while_already_indexing(live_server):
    """Concurrent-index guard: a second index start while the collection is
    already ``indexing`` is rejected with 409; ready re-arms it."""
    from taosmd.collections import CollectionStore

    base, data_dir, source_dir = live_server
    col = _create(base, source_dir)
    store = CollectionStore(data_dir)
    try:
        store.set_status(col["id"], "indexing")
        status, body = _req(
            "POST", f"{base}/collections/{col['id']}/index", token=_TOKEN,
        )
        assert status == 409
        assert "indexing" in body["error"]
        # Back to a settled state: indexing is allowed again.
        store.set_status(col["id"], "ready")
    finally:
        store.close()
    status, _ = _req(
        "POST", f"{base}/collections/{col['id']}/index", token=_TOKEN,
    )
    assert status == 202
    _wait_ready(base, col["id"])


def test_index_unknown_404(live_server):
    base, _, _ = live_server
    status, _ = _req(
        "POST", f"{base}/collections/col-000000000000/index", token=_TOKEN,
    )
    assert status == 404


# ---------------------------------------------------------------------------
# Delete (archive)
# ---------------------------------------------------------------------------

def test_delete_archives_reversibly(live_server):
    base, _, source_dir = live_server
    col = _create(base, source_dir)
    status, body = _req("DELETE", f"{base}/collections/{col['id']}", token=_TOKEN)
    assert status == 200
    assert body["collection"]["status"] == "archived"
    # Hidden from the default listing, still fetchable by id (nothing destroyed).
    status, body = _req("GET", f"{base}/collections", token=_TOKEN)
    assert body["collections"] == []
    status, body = _req("GET", f"{base}/collections/{col['id']}", token=_TOKEN)
    assert status == 200
    assert body["collection"]["status"] == "archived"


def test_code_search_from_create_to_search(live_server):
    """The calls an integrator makes, in order: create, index, wait, grant, search."""
    base, _, source_dir = live_server
    (source_dir / "limits.py").write_text("SHOT_LIMIT = 12\n\n\ndef rewind(roll):\n    return roll[::-1]\n")
    status, version = _req("GET", f"{base}/version")
    assert status == 200 and "code-search.v1" in version["capabilities"]
    status, body = _req("POST", f"{base}/collections", {
        "name": "code", "kind": "codebase", "source_path": str(source_dir)}, token=_TOKEN)
    assert status == 200, body
    cid = body["collection"]["id"]
    assert _req("POST", f"{base}/collections/{cid}/index", {}, token=_TOKEN)[0] == 202
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        col = _req("GET", f"{base}/collections/{cid}", token=_TOKEN)[1]["collection"]
        if col["status"] in ("ready", "error"):
            break
        time.sleep(0.05)
    assert col["status"] == "ready" and col["stats"]["code_files_indexed"] == 1
    ask = {"query": "SHOT_LIMIT", "agent": "coder", "collections": [cid], "collections_only": True}
    assert _req("POST", f"{base}/search", ask, token=_TOKEN) == (200, {"hits": []})
    assert _req("POST", f"{base}/collections/{cid}/grants", {"agent": "coder"}, token=_TOKEN)[0] == 200
    hit = _req("POST", f"{base}/search", ask, token=_TOKEN)[1]["hits"][0]
    assert (hit["source"], hit["place"], hit["metadata"]["file_path"]) == ("code", 1, "limits.py")
    assert (hit["metadata"]["line_start"], hit["metadata"]["symbol"]) == (1, "SHOT_LIMIT")
