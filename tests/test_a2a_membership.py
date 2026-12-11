"""Tests for A2A thread membership: store, service layer, and HTTP endpoints.

Covers the four membership service functions added in tsk-a3rwa4:
``a2a_create_thread``, ``a2a_list_members``, ``a2a_add_member``,
``a2a_remove_member``.
"""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

import jwt as pyjwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from taosmd import api as taosmd_api
from taosmd import http_server, registry_auth, service
from taosmd.registry_auth import REGISTRY_ISS
from taosmd.a2a_membership import MembershipStore
from taosmd.archive import ArchiveStore, EVENT_A2A


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder -- no ONNX/QMD model required."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = hash(text) & 0xFFFFFFFF
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


_PRIV = Ed25519PrivateKey.generate()
_PRIV_PEM = _PRIV.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
).decode()
_PUB_PEM = _PRIV.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode()


def _token(sub: str) -> str:
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS}, _PRIV_PEM, algorithm="EdDSA")


def _registry_opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": _PUB_PEM})
    return json.dumps([])


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Isolated data dir with a clean stores cache for each test."""
    data_dir = tmp_path / "taosmd-a2a-mem"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    yield data_dir
    for s in list(taosmd_api._stores_cache.values()):
        for store in (s.get("archive"), s.get("vector"), s.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass
        mstore = MembershipStore(str(data_dir))
        try:
            asyncio.run(mstore.close())
        except Exception:
            pass


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """HTTP server on an ephemeral port against an isolated data dir."""
    data_dir = tmp_path / "taosmd-a2a-mem-http"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=_registry_opener, expected_iss=REGISTRY_ISS,
    )
    httpd = http_server.make_server(
        "127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier,
    )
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


def _auth_headers(payload: dict | None, default: str | None = None) -> dict:
    """Membership writes carry a token whose sub is the body ``agent``."""
    headers = {"Content-Type": "application/json"}
    sub = (payload or {}).get("agent") or default
    if isinstance(sub, str) and sub:
        headers["Authorization"] = f"Bearer {_token(sub)}"
    return headers


def _http_post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers=_auth_headers(payload), method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def _http_delete(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers=_auth_headers(payload), method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def _get(url: str) -> tuple[int, dict]:
    # Member threads are readable by members only; "carol" owns them here.
    req = urllib.request.Request(url, headers=_auth_headers(None, "carol"), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


# ---------------------------------------------------------------------------
# MembershipStore unit tests
# ---------------------------------------------------------------------------

def test_membership_store_data_dir_none(tmp_path, monkeypatch):
    """MembershipStore tolerates data_dir=None by falling back to the default."""
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    store = MembershipStore(None)
    assert store._path == tmp_path / "a2a-membership.db"
    assert store._path.exists()
    asyncio.run(store.close())


def test_membership_store_creates_db(tmp_path):
    """Store creates the SQLite file and schema on open."""
    data_dir = tmp_path / "store"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    row = store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='a2a_membership'"
    ).fetchone()
    assert row is not None
    asyncio.run(store.close())


def test_membership_store_migration_applied(tmp_path):
    """The a2a_membership migration runs and stamps user_version."""
    from taosmd import _db, migrations

    data_dir = tmp_path / "mig"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    conn = _db.connect(str(data_dir / "a2a-membership.db"))
    try:
        version = migrations.migrate(conn, "a2a_membership")
        assert version.to_version == migrations.latest_version("a2a_membership")
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == \
            migrations.latest_version("a2a_membership")
    finally:
        conn.close()
        asyncio.run(store.close())


def test_membership_store_add_and_get(tmp_path):
    """add_membership writes a row; get_membership retrieves it."""
    data_dir = tmp_path / "crud"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        mid = asyncio.run(store.add_membership("thread-1", "alice", role="owner"))
        assert mid > 0
        m = asyncio.run(store.get_membership("thread-1", "alice"))
        assert m is not None
        assert m.thread == "thread-1"
        assert m.principal_id == "alice"
        assert m.role == "owner"
        assert m.removed_at is None
    finally:
        asyncio.run(store.close())


def test_membership_store_falsy_timestamp_created(tmp_path):
    """created_at=0 (epoch) is preserved, not replaced with time.time()."""
    data_dir = tmp_path / "ts"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner", created_at=0))
        m = asyncio.run(store.get_membership("t1", "alice"))
        assert m is not None
        assert m.created_at == 0
    finally:
        asyncio.run(store.close())


def test_membership_store_falsy_timestamp_removed(tmp_path):
    """removed_at=0 (epoch) is preserved, not replaced with time.time()."""
    data_dir = tmp_path / "ts2"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner", created_at=100))
        result = asyncio.run(store.remove_membership("t1", "alice", removed_at=0))
        assert result is True
        row = store._conn.execute(
            "SELECT removed_at FROM a2a_membership WHERE thread='t1' AND principal_id='alice'"
        ).fetchone()
        assert row["removed_at"] == 0
    finally:
        asyncio.run(store.close())


def test_membership_store_remove_is_zero_loss(tmp_path):
    """remove_membership marks inactive but the row persists."""
    data_dir = tmp_path / "zl"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.remove_membership("t1", "alice"))
        m = asyncio.run(store.get_membership("t1", "alice"))
        assert m is None
        has_any = asyncio.run(store.has_any_membership("t1"))
        assert has_any is True
    finally:
        asyncio.run(store.close())


def test_membership_store_list_active_members(tmp_path):
    """list_active_members returns active rows ordered by role then name."""
    data_dir = tmp_path / "list"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "zoe", role="member"))
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.add_membership("t1", "bob", role="member"))
        members = asyncio.run(store.list_active_members("t1"))
        assert len(members) == 3
        assert members[0].role == "owner"
        assert members[0].principal_id == "alice"
        assert [m.role for m in members] == ["owner", "member", "member"]
    finally:
        asyncio.run(store.close())


def test_membership_store_get_thread_owners(tmp_path):
    """get_thread_owners returns only active owners."""
    data_dir = tmp_path / "owners"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.add_membership("t1", "bob", role="member"))
        owners = asyncio.run(store.get_thread_owners("t1"))
        assert len(owners) == 1
        assert owners[0].principal_id == "alice"
    finally:
        asyncio.run(store.close())


def test_membership_store_open_thread_no_rows(tmp_path):
    """A thread with no membership rows reports has_any_membership=False."""
    data_dir = tmp_path / "open"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        assert asyncio.run(store.has_any_membership("ghost")) is False
    finally:
        asyncio.run(store.close())


def test_membership_store_re_add_after_removal(tmp_path):
    """Adding a previously removed member reactivates the row (zero-loss)."""
    data_dir = tmp_path / "react"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.remove_membership("t1", "alice"))
        assert asyncio.run(store.has_any_membership("t1")) is True
        assert asyncio.run(store.get_membership("t1", "alice")) is None
        asyncio.run(store.add_membership("t1", "alice", role="member"))
        m = asyncio.run(store.get_membership("t1", "alice"))
        assert m is not None
        assert m.role == "member"
        assert m.removed_at is None
    finally:
        asyncio.run(store.close())


# ---------------------------------------------------------------------------
# Service-layer: a2a_create_thread
# ---------------------------------------------------------------------------

def test_create_thread_creator_is_owner(isolated_data_dir):
    """The caller is added as owner; participants are members."""
    dd = str(isolated_data_dir)
    result = asyncio.run(service.a2a_create_thread(
        "proj-x", ["alice", "bob"], "carol", data_dir=dd,
    ))
    assert result["thread"] == "proj-x"
    assert result["created"] is True
    members = result["active_members"]
    assert len(members) == 3
    owner = next(m for m in members if m["principal_id"] == "carol")
    assert owner["role"] == "owner"
    alice = next(m for m in members if m["principal_id"] == "alice")
    assert alice["role"] == "member"


def test_create_thread_caller_not_in_participants(isolated_data_dir):
    """Caller listed in participants is not duplicated."""
    dd = str(isolated_data_dir)
    result = asyncio.run(service.a2a_create_thread(
        "proj-y", ["alice", "carol"], "carol", data_dir=dd,
    ))
    ids = [m["principal_id"] for m in result["active_members"]]
    assert ids.count("carol") == 1
    carol = next(m for m in result["active_members"] if m["principal_id"] == "carol")
    assert carol["role"] == "owner"


def test_create_thread_empty_participants_raises(isolated_data_dir):
    """Empty participants list raises ValueError."""
    dd = str(isolated_data_dir)
    with pytest.raises(ValueError, match="participants"):
        asyncio.run(service.a2a_create_thread("t", [], "alice", data_dir=dd))


def test_create_thread_duplicate_raises(isolated_data_dir):
    """Creating a thread that already exists raises ValueError."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice"], "bob", data_dir=dd))
    with pytest.raises(ValueError, match="already exists"):
        asyncio.run(service.a2a_create_thread("t1", ["carol"], "dave", data_dir=dd))


# ---------------------------------------------------------------------------
# Service-layer: a2a_list_members
# ---------------------------------------------------------------------------

def test_list_members_returns_owners_first(isolated_data_dir):
    """list_members returns active members with owners first, then members alphabetical."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["zoe", "alice", "bob"], "carol", data_dir=dd))
    members = asyncio.run(service.a2a_list_members("t1", data_dir=dd))
    ids = [m["principal_id"] for m in members]
    # owner (carol) should come first, then members alphabetically
    assert ids[0] == "carol"
    assert ids[1:] == sorted(ids[1:])
    assert set(ids) == {"alice", "bob", "carol", "zoe"}


def test_list_members_open_thread_returns_empty(isolated_data_dir):
    """A thread with no membership rows returns [] (open/legacy)."""
    dd = str(isolated_data_dir)
    members = asyncio.run(service.a2a_list_members("ghost", data_dir=dd))
    assert members == []


# ---------------------------------------------------------------------------
# Service-layer: a2a_add_member
# ---------------------------------------------------------------------------

def test_add_member_by_owner(isolated_data_dir):
    """An owner can add a member to the thread."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice"], "carol", data_dir=dd))
    result = asyncio.run(service.a2a_add_member("t1", "dave", "carol", data_dir=dd))
    assert result["added"] is True
    assert result["principal_id"] == "dave"
    members = asyncio.run(service.a2a_list_members("t1", data_dir=dd))
    dave = next(m for m in members if m["principal_id"] == "dave")
    assert dave["role"] == "member"


def test_add_member_while_add_member(isolated_data_dir):
    """A member cannot add another member."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    with pytest.raises(PermissionError, match="not an owner"):
        asyncio.run(service.a2a_add_member("t1", "dave", "alice", data_dir=dd))


def test_add_member_already_member(isolated_data_dir):
    """Adding a principal who is already an active member returns already_member."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    result = asyncio.run(service.a2a_add_member("t1", "alice", "carol", data_dir=dd))
    assert result["added"] is False
    assert result["already_member"] is True


# ---------------------------------------------------------------------------
# Service-layer: a2a_remove_member
# ---------------------------------------------------------------------------

def test_remove_member_by_owner(isolated_data_dir):
    """An owner can remove a member."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    result = asyncio.run(service.a2a_remove_member("t1", "alice", "carol", data_dir=dd))
    assert result["removed"] is True
    remaining = asyncio.run(service.a2a_list_members("t1", data_dir=dd))
    ids = [m["principal_id"] for m in remaining]
    assert "alice" not in ids
    assert "bob" in ids
    assert "carol" in ids


def test_remove_member_non_owner_raises(isolated_data_dir):
    """A member cannot remove another member."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    with pytest.raises(PermissionError, match="not an owner"):
        asyncio.run(service.a2a_remove_member("t1", "bob", "alice", data_dir=dd))


def test_remove_last_owner_raises(isolated_data_dir):
    """Cannot remove the last owner of a thread."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice"], "carol", data_dir=dd))
    with pytest.raises(ValueError, match="last owner"):
        asyncio.run(service.a2a_remove_member("t1", "carol", "carol", data_dir=dd))


def test_remove_not_found_returns_false(isolated_data_dir):
    """Removing a principal who is not a member returns not_found."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice"], "carol", data_dir=dd))
    result = asyncio.run(service.a2a_remove_member("t1", "ghost", "carol", data_dir=dd))
    assert result["removed"] is False
    assert result["not_found"] is True


def test_remove_then_readd_same_role(isolated_data_dir):
    """After removal, the principal can be re-added."""
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    asyncio.run(service.a2a_remove_member("t1", "alice", "carol", data_dir=dd))
    result = asyncio.run(service.a2a_add_member("t1", "alice", "carol", data_dir=dd))
    assert result["added"] is True


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------

def test_http_a2a_create_thread(live_server):
    """POST /a2a/threads creates a thread and returns active members."""
    status, body = _http_post(f"{live_server}/a2a/threads",
                              {"thread": "ht-1", "participants": ["alice"], "agent": "carol"})
    assert status == 200, body
    assert body["thread"] == "ht-1"
    assert body["created"] is True
    assert len(body["active_members"]) == 2
    assert any(m["role"] == "owner" for m in body["active_members"])


def test_http_a2a_create_thread_missing_fields(live_server):
    """POST /a2a/threads without required fields returns 400."""
    status, body = _http_post(f"{live_server}/a2a/threads", {"thread": "x", "agent": "y"})
    assert status == 400


def test_http_a2a_create_thread_invalid_none(live_server):
    """POST /a2a/threads with participants=[None] returns 500.

    A None element is rejected by the service layer as a ValueError, which
    surfaces as a 500 via the normal unhandled-error path rather than a 400.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "inv-none", "participants": [None], "agent": "carol"},
    )
    assert status == 500


def test_http_a2a_create_thread_invalid_dict(live_server):
    """POST /a2a/threads with participants=[{'a': 1}] returns 500.

    A dict element is rejected by the service layer as a ValueError, which
    surfaces as a 500 via the normal unhandled-error path.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "inv-dict", "participants": [{"a": 1}], "agent": "carol"},
    )
    assert status == 500


def test_http_a2a_create_thread_invalid_int(live_server):
    """POST /a2a/threads with participants=[123] returns 500.

    An int element is rejected by the service layer as a ValueError, which
    surfaces as a 500 via the normal unhandled-error path.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "inv-int", "participants": [123], "agent": "carol"},
    )
    assert status == 500


def test_http_a2a_create_thread_invalid_empty_string(live_server):
    """POST /a2a/threads with participants=[''] returns 500.

    An empty-string principal is rejected by the service layer as a
    ValueError, which surfaces as a 500 via the normal unhandled-error path.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "inv-empty", "participants": [""], "agent": "carol"},
    )
    assert status == 500


def test_http_a2a_create_thread_control_valid(live_server):
    """Control: participants=['alice'] returns 200.

    This control validates that the per-element validation is
    discriminating -- it must still accept valid non-empty string
    participants, proving the 500s above are genuine rejections of bad
    input and not a blanket failure of the endpoint.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "ctrl-valid", "participants": ["alice"], "agent": "carol"},
    )
    assert status == 200
    assert body["created"] is True


def test_http_a2a_create_thread_duplicate_returns_200(live_server):
    """POST /a2a/threads with duplicate participants returns 200.

    Duplicates are silently de-duplicated (not rejected), so a valid
    thread is still created with each principal appearing exactly once.
    """
    status, body = _http_post(
        f"{live_server}/a2a/threads",
        {"thread": "dup-200", "participants": ["alice", "alice"], "agent": "carol"},
    )
    assert status == 200
    assert body["created"] is True
    ids = [m["principal_id"] for m in body["active_members"]]
    assert ids.count("alice") == 1
    assert ids.count("carol") == 1


def test_http_a2a_list_members(live_server):
    """GET /a2a/threads/{thread}/members returns members."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-2", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _get(f"{live_server}/a2a/threads/ht-2/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert set(ids) == {"alice", "bob", "carol"}


def test_http_a2a_list_members_open_thread(live_server):
    """GET /a2a/threads/{thread}/members for unknown thread returns empty."""
    status, body = _get(f"{live_server}/a2a/threads/ghost/members")
    assert status == 200, body
    assert body["members"] == []


def test_http_a2a_add_member(live_server):
    """POST /a2a/threads/{thread}/members adds a member."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-3", "participants": ["alice"], "agent": "carol"})
    status, body = _http_post(f"{live_server}/a2a/threads/ht-3/members",
                              {"principal_id": "dave", "agent": "carol"})
    assert status == 200, body
    assert body["added"] is True


def test_http_a2a_add_member_non_owner(live_server):
    """POST /a2a/threads/{thread}/members by a non-owner returns 403 (PermissionError)."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-4", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _http_post(f"{live_server}/a2a/threads/ht-4/members",
                              {"principal_id": "dave", "agent": "alice"})
    assert status == 403


def test_http_a2a_remove_member(live_server):
    """DELETE /a2a/threads/{thread}/members/{principal} removes a member."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-5", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _http_delete(
        f"{live_server}/a2a/threads/ht-5/members/alice", {"agent": "carol"},
    )
    assert status == 200, body
    assert body["removed"] is True

    # Verify the member is gone
    status, body = _get(f"{live_server}/a2a/threads/ht-5/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert "alice" not in ids
    assert "bob" in ids
    assert "carol" in ids


def test_http_a2a_remove_last_owner(live_server):
    """DELETE last owner returns 500 (ValueError -> 500 via the normal path)."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-6", "participants": ["alice"], "agent": "carol"})
    status, body = _http_delete(
        f"{live_server}/a2a/threads/ht-6/members/carol", {"agent": "carol"},
    )
    assert status == 500


def test_http_a2a_remove_member_non_owner(live_server):
    """DELETE by a non-owner returns 403 (PermissionError)."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "ht-7", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _http_delete(
        f"{live_server}/a2a/threads/ht-7/members/bob", {"agent": "alice"},
    )
    assert status == 403


def test_archive_event_lands_on_add_and_remove(isolated_data_dir):
    """a2a_add_member and a2a_remove_member must actually record archive
    events, not merely return \"archived\": true.

    Each call site is pinned separately by filtering on ``principal_id`` so
    that a no-op ``archive_membership_created`` at one site does not go red
    via events emitted by the other.
    """
    dd = str(isolated_data_dir)
    asyncio.run(service.a2a_create_thread("t1", ["alice", "bob"], "carol", data_dir=dd))
    asyncio.run(service.a2a_add_member("t1", "dave", "carol", data_dir=dd))
    asyncio.run(service.a2a_remove_member("t1", "dave", "carol", data_dir=dd))

    archive = ArchiveStore(
        archive_dir=str(isolated_data_dir / "archive"),
        index_path=str(isolated_data_dir / "archive-index.db"),
    )
    asyncio.run(archive.init())
    try:
        events = asyncio.run(archive.query(event_type=EVENT_A2A, limit=1000))
        created_principals: set[str] = set()
        removed_principals: set[str] = set()
        for e in events:
            data = json.loads(e.get("data_json", "{}"))
            action = data.get("admin_action")
            pid = data.get("principal_id")
            if action == "membership_created" and pid:
                created_principals.add(pid)
            if action == "membership_removed" and pid:
                removed_principals.add(pid)
        assert "dave" in created_principals
        assert "carol" in created_principals
        assert "dave" in removed_principals
    finally:
        asyncio.run(archive.close())


def test_create_thread_duplicate_one_archive_event_unless_created_at(isolated_data_dir):
    """Duplicate participants must produce exactly ONE membership_created
    archive event and an unchanged created_at in the store.

    Without de-duplication, the second ``add_membership`` call triggers the
    ON CONFLICT path (``created_at = excluded.created_at``), overwriting the
    first value, and ``archive_membership_created`` emits a second event.
    A 200 from the service is not sufficient evidence -- the archive and
    store are re-read to confirm exactly one write landed.
    """
    dd = str(isolated_data_dir)
    result = asyncio.run(service.a2a_create_thread(
        "dup-t", ["alice", "alice"], "carol", data_dir=dd,
    ))
    assert result["created"] is True

    store = MembershipStore(dd)
    try:
        row = store._conn.execute(
            "SELECT created_at FROM a2a_membership "
            "WHERE thread='dup-t' AND principal_id='alice'"
        ).fetchone()
        assert row is not None
        created_at = row["created_at"]
        assert created_at is not None and created_at > 0

        row_count = store._conn.execute(
            "SELECT COUNT(*) as n FROM a2a_membership "
            "WHERE thread='dup-t' AND principal_id='alice'"
        ).fetchone()
        assert row_count["n"] == 1

        m = asyncio.run(store.get_membership("dup-t", "alice"))
        assert m is not None
        assert m.created_at == created_at
    finally:
        asyncio.run(store.close())

    archive = ArchiveStore(
        archive_dir=str(isolated_data_dir / "archive"),
        index_path=str(isolated_data_dir / "archive-index.db"),
    )
    asyncio.run(archive.init())
    try:
        events = asyncio.run(archive.query(event_type=EVENT_A2A, limit=1000))
        alice_events = [
            json.loads(e.get("data_json", "{}"))
            for e in events
            if json.loads(e.get("data_json", "{}")).get("admin_action") == "membership_created"
            and json.loads(e.get("data_json", "{}")).get("principal_id") == "alice"
        ]
        assert len(alice_events) == 1, (
            f"expected exactly 1 membership_created event for alice, "
            f"got {len(alice_events)}"
        )
    finally:
        asyncio.run(archive.close())


# ---------------------------------------------------------------------------
# Removed-owner tests (pins removed_at IS NULL guards)
# ---------------------------------------------------------------------------

def test_removed_owner_cannot_pass_acl(tmp_path):
    """is_principal_owner must return False for a removed owner.

    Mutation: dropping ``removed_at IS NULL`` from the is_principal_owner
    query would let a removed owner keep passing the ownership ACL.
    """
    data_dir = tmp_path / "acl"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.add_membership("t1", "bob", role="member"))
        assert asyncio.run(store.is_principal_owner("t1", "alice")) is True
        asyncio.run(store.remove_membership("t1", "alice"))
        assert asyncio.run(store.is_principal_owner("t1", "alice")) is False
        assert asyncio.run(store.is_principal_owner("t1", "bob")) is False
    finally:
        asyncio.run(store.close())


def test_removed_owner_excluded_from_owners_list(tmp_path):
    """get_thread_owners must not include removed owners.

    Mutation: dropping ``removed_at IS NULL`` from the get_thread_owners
    query would let removed owners count toward the last-owner guard.
    """
    data_dir = tmp_path / "owners2"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.add_membership("t1", "dave", role="owner"))
        asyncio.run(store.remove_membership("t1", "alice"))
        owners = asyncio.run(store.get_thread_owners("t1"))
        assert len(owners) == 1
        assert owners[0].principal_id == "dave"
    finally:
        asyncio.run(store.close())


def test_remove_membership_idempotent_preserves_removed_at(tmp_path):
    """remove_membership must not overwrite an existing removed_at.

    Mutation: dropping ``removed_at IS NULL`` from the WHERE clause in
    remove_membership would let a re-removal overwrite the original
    removed_at timestamp, violating zero-loss.
    """
    data_dir = tmp_path / "rm"
    data_dir.mkdir()
    store = MembershipStore(str(data_dir))
    try:
        asyncio.run(store.add_membership("t1", "alice", role="owner"))
        asyncio.run(store.remove_membership("t1", "alice", removed_at=100.0))
        row = store._conn.execute(
            "SELECT removed_at FROM a2a_membership WHERE thread='t1' AND principal_id='alice'"
        ).fetchone()
        assert row["removed_at"] == 100.0
        asyncio.run(store.remove_membership("t1", "alice", removed_at=200.0))
        row = store._conn.execute(
            "SELECT removed_at FROM a2a_membership WHERE thread='t1' AND principal_id='alice'"
        ).fetchone()
        assert row["removed_at"] == 100.0
    finally:
        asyncio.run(store.close())


# ---------------------------------------------------------------------------
# Routing guard tests (HTTP 404 for missing thread/principal)
# ---------------------------------------------------------------------------

def test_http_a2a_list_members_missing_thread(live_server):
    """GET /a2a/threads//members returns 404 (thread name required)."""
    status, body = _get(f"{live_server}/a2a/threads//members")
    assert status == 404
    assert "thread name required" in body.get("error", "")


def test_http_a2a_thread_messages_missing_thread(live_server):
    """GET /a2a/threads//messages returns 404 (thread name required)."""
    status, body = _get(f"{live_server}/a2a/threads//messages")
    assert status == 404
    assert "thread name required" in body.get("error", "")


def test_http_a2a_add_member_missing_thread(live_server):
    """POST /a2a/threads//members returns 404 (thread name required)."""
    status, body = _http_post(
        f"{live_server}/a2a/threads//members", {"principal_id": "dave", "agent": "carol"},
    )
    assert status == 404
    assert "thread name required" in body.get("error", "")


def test_http_a2a_remove_member_missing_thread_or_principal(live_server):
    """DELETE /a2a/threads//members/someone returns 404 (thread name required)."""
    status, body = _http_delete(
        f"{live_server}/a2a/threads//members/someone", {"agent": "carol"},
    )
    assert status == 404
    assert "thread name and principal required" in body.get("error", "")


# ---------------------------------------------------------------------------
# Percent-decoding test (%40 -> @)
# ---------------------------------------------------------------------------

def test_http_a2a_remove_member_percent_encoded_principal(live_server):
    """DELETE /a2a/threads/{t}/members/%40bob removes @bob (not not-found).

    Regression: without unquote(), the server sees the literal ``%40bob``
    in the path, fails to find the row, and returns 200 with
    ``removed: false, not_found: true`` -- a silent failure that reads as
    success at the status-code layer.
    """
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "enc", "participants": ["@bob"], "agent": "carol"})
    status, body = _http_delete(
        f"{live_server}/a2a/threads/enc/members/%40bob", {"agent": "carol"},
    )
    assert status == 200, body
    assert body["removed"] is True
    assert body.get("not_found", False) is False

    status, body = _get(f"{live_server}/a2a/threads/enc/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert "@bob" not in ids


# ---------------------------------------------------------------------------
# Percent-decoding tests for thread name (the blocking defect of tsk-qzlijt)
# ---------------------------------------------------------------------------

def test_http_a2a_list_members_percent_encoded_thread(live_server):
    """GET /a2a/threads/{thread}/members with percent-encoded thread name.

    Regression: without unquote(), the server sees ``proj%20x`` literally,
    fails to match the stored thread ``proj x``, and returns 200 with an
    empty member list -- indistinguishable from an empty thread.
    """
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "proj x", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _get(f"{live_server}/a2a/threads/proj%20x/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert set(ids) == {"alice", "bob", "carol"}


def test_http_a2a_add_member_percent_encoded_thread(live_server):
    """POST /a2a/threads/{thread}/members with percent-encoded thread name."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "proj y", "participants": ["alice"], "agent": "carol"})
    status, body = _http_post(
        f"{live_server}/a2a/threads/proj%20y/members",
        {"principal_id": "dave", "agent": "carol"},
    )
    assert status == 200, body
    assert body["added"] is True
    status, body = _get(f"{live_server}/a2a/threads/proj%20y/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert "dave" in ids


def test_http_a2a_remove_member_percent_encoded_thread(live_server):
    """DELETE /a2a/threads/{thread}/members/{principal} with percent-encoded thread."""
    _http_post(f"{live_server}/a2a/threads",
               {"thread": "proj z", "participants": ["alice", "bob"], "agent": "carol"})
    status, body = _http_delete(
        f"{live_server}/a2a/threads/proj%20z/members/alice", {"agent": "carol"},
    )
    assert status == 200, body
    assert body["removed"] is True
    status, body = _get(f"{live_server}/a2a/threads/proj%20z/members")
    assert status == 200, body
    ids = [m["principal_id"] for m in body["members"]]
    assert "alice" not in ids
    assert "bob" in ids
    assert "carol" in ids


# ---------------------------------------------------------------------------
# End-to-end probe: RemoteClient against a live server, space in thread name
# ---------------------------------------------------------------------------

def test_remote_membership_percent_encoded_thread(live_server):
    """End-to-end: RemoteClient round-trips membership ops on a thread whose
    name contains a space, exercising client encoding + server decoding on all
    three routes plus the list path that returns empty without the fix.
    """
    from taosmd.remote import RemoteClient
    rc = RemoteClient(live_server, token=_token("carol"))
    thread = "proj x"

    # Create the thread via RemoteClient (thread name goes in JSON body).
    result = asyncio.run(rc.a2a_create_thread(thread, ["alice", "bob"], "carol"))
    assert result["thread"] == thread
    assert result["created"] is True

    # List members: without unquote(), server sees "proj%20x" and returns [].
    members = asyncio.run(rc.a2a_list_members(thread=thread))
    ids = {m["principal_id"] for m in members}
    assert ids == {"alice", "bob", "carol"}, f"expected 3 members, got {ids}"

    # Add a member (-- without quote(), raw f-string raises InvalidURL).
    result = asyncio.run(rc.a2a_add_member(thread, "dave", "carol"))
    assert result["added"] is True
    members = asyncio.run(rc.a2a_list_members(thread=thread))
    ids = {m["principal_id"] for m in members}
    assert "dave" in ids

    # Remove a member (-- without quote(), raw f-string raises InvalidURL).
    result = asyncio.run(rc.a2a_remove_member(thread, "alice", "carol"))
    assert result["removed"] is True
    members = asyncio.run(rc.a2a_list_members(thread=thread))
    ids = {m["principal_id"] for m in members}
    assert "alice" not in ids
    assert "bob" in ids
    assert "carol" in ids
