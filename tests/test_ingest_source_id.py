"""Idempotent ingest keyed on an optional per-turn ``source_id``.

Retrying a turn with the same (shelf, source_id) stores exactly one archive
row and one vector row; the retried call reports a duplicate carrying the
existing row's ids. Without ``source_id`` nothing changes. Real stores in a
tmp data dir with a deterministic fake embedder (no ONNX/QMD needed).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import json
import threading
from datetime import datetime, timezone

import pytest

import taosmd
from taosmd import api as taosmd_api
from taosmd import http_server
from taosmd import registry_auth
from taosmd.answer_context import _sanitise_field
from taosmd.registry_auth import REGISTRY_ISS

TEXT = "The turn to retry exactly as written."
SOURCE_ID = "t1|alice"


class _ServerCtx:
    def __init__(self, url, httpd, stores):
        self.url = url
        self.httpd = httpd
        self.stores = stores

    def run(self, coro):
        return self.httpd.service_loop.run(coro)


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so identical texts match."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Isolated data dir + clean stores cache, torn down after the test."""
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    yield data_dir
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (
            stores.get("archive"),
            stores.get("vector"),
            stores.get("kg"),
            stores.get("claims"),
        ):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


@pytest.fixture
def live_server_ctx(tmp_path, monkeypatch):
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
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


def _post(
    base_url: str, payload: dict, headers: dict | None = None
) -> tuple[int, dict]:
    import urllib.error
    import urllib.request

    data = json.dumps(payload).encode()
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"{base_url}/ingest", data=data, headers=req_headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


# ---------------------------------------------------------------------------
# registry-auth test fixtures (opt-in crypto extra, imported lazily below)
# ---------------------------------------------------------------------------

_priv = None
_pub_pem = None


def _ensure_keys():
    """Generate (once) the EdDSA key pair used by the registry-auth tests.

    The crypto stack is imported lazily so this module still imports without
    it; the two auth tests importorskip jwt/cryptography first.
    """
    global _priv, _pub_pem
    if _priv is None:
        from cryptography.hazmat.primitives import serialization  # noqa: PLC0415
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,  # noqa: PLC0415
        )

        _priv = Ed25519PrivateKey.generate()
        _pub_pem = (
            _priv.public_key()
            .public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            .decode()
        )


def _registry_opener(url: str, token=None) -> str:
    _ensure_keys()
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": _pub_pem})
    return json.dumps([])


def _registry_verifier():
    _ensure_keys()
    return registry_auth.verifier_from_url(
        "http://reg.test", opener=_registry_opener, expected_iss=REGISTRY_ISS
    )


def _mint_token(sub: str) -> str:
    _ensure_keys()
    import jwt as pyjwt  # noqa: PLC0415 - imported lazily by the auth tests only

    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS}, _priv, algorithm="EdDSA")


@contextlib.contextmanager
def _verified_live_server_ctx(tmp_path, monkeypatch, verifier):
    """Live /ingest server with a registry verifier configured.

    Mirrors ``live_server_ctx`` but wires ``verifier`` into ``make_server`` so
    Bearer tokens are verified (bad token -> 403) before source_id validation.
    """
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    httpd = http_server.make_server(
        "127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier
    )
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


def _turn(source_id=SOURCE_ID):
    return {"role": "user", "content": TEXT, "source_id": source_id}


def _ingest(data_dir, agent="alice", source_id=SOURCE_ID, project=None):
    return asyncio.run(
        taosmd.ingest(
            _turn(source_id), agent=agent, project=project, data_dir=str(data_dir)
        )
    )


def _archive_rows(stores, agent):
    return asyncio.run(
        stores["archive"].query(event_type="conversation", agent_name=agent)
    )


def _vector_rows(stores):
    rows = (
        stores["vector"]
        ._conn.execute("SELECT id, text, metadata_json FROM vector_memory ORDER BY id")
        .fetchall()
    )
    return [(r[0], r[1], json.loads(r[2])) for r in rows]


# ---------------------------------------------------------------------------
# (a) same turn, same source_id, twice -> one row; second call is a duplicate
# ---------------------------------------------------------------------------


def test_same_source_id_is_stored_once(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    # Degraded store: every vector add() returns -1, so no vector row is ever
    # stored; dedup must still hold via the archive row stamped with source_id.
    async def _fail_add(text: str, metadata: dict | None = None, since=None) -> int:
        return -1

    stores["vector"].add = _fail_add  # type: ignore[assignment]

    first = _ingest(isolated)
    assert first["archived"] == 1
    assert "duplicate" not in first

    archive_id = _archive_rows(stores, "alice")[0]["id"]
    assert len(_vector_rows(stores)) == 0

    # Retry: no vector row exists, so the archive row must be found instead
    # and reported as a duplicate instead of archiving a second row.
    second = _ingest(isolated)
    assert second["archived"] == 0
    assert second["duplicate"] is True
    assert second["agent"] == "alice"
    assert second["archive_id"] == archive_id

    # source_id lands in the stored user metadata of the archive row.
    assert (
        json.loads(_archive_rows(stores, "alice")[0]["data_json"])["source_id"]
        == SOURCE_ID
    )

    # Still exactly one archive row and no vector rows after the retry.
    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_vector_rows(stores)) == 0


# ---------------------------------------------------------------------------
# (b) same idempotency over HTTP POST /ingest
# ---------------------------------------------------------------------------


def test_source_id_idempotent_over_http(live_server_ctx):
    ctx = live_server_ctx
    body1 = _post(ctx.url, {"text": TEXT, "agent": "alice", "source_id": SOURCE_ID})
    assert body1[0] == 200, body1
    assert body1[1]["archived"] == 1

    body2 = _post(ctx.url, {"text": TEXT, "agent": "alice", "source_id": SOURCE_ID})
    assert body2[0] == 200, body2
    assert body2[1]["duplicate"] is True
    assert body2[1]["archived"] == 0

    # Store access must run on the server's thread-affine loop.
    async def _counts():
        arc = await ctx.stores["archive"].query(
            event_type="conversation", agent_name="alice"
        )
        vrows = (
            ctx.stores["vector"]
            ._conn.execute(
                "SELECT id, text, metadata_json FROM vector_memory ORDER BY id"
            )
            .fetchall()
        )
        return arc, [(r[0], r[1], json.loads(r[2])) for r in vrows]

    archive_rows, vector_rows = ctx.run(_counts())
    assert len(archive_rows) == 1
    assert len(vector_rows) == 1


def test_invalid_source_id_returns_400_over_http(live_server_ctx):
    ctx = live_server_ctx
    for bad in ("", 7, "x" * 513):
        status, body = _post(
            ctx.url, {"text": TEXT, "agent": "alice", "source_id": bad}
        )
        assert status == 400, (bad, body)
        assert "source_id" in body.get("error", "")

    # Nothing was written for the invalid attempts.
    async def _count():
        return await ctx.stores["archive"].query(
            event_type="conversation", agent_name="alice"
        )

    assert len(ctx.run(_count())) == 0


# ---------------------------------------------------------------------------
# (c) same source_id on two different shelves -> two turns
# ---------------------------------------------------------------------------


def test_source_id_is_scoped_to_shelf(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    _ingest(isolated, agent="alice")
    _ingest(isolated, agent="bob")

    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_archive_rows(stores, "bob")) == 1
    assert len(_vector_rows(stores)) == 2


# ---------------------------------------------------------------------------
# (c) same source_id on two different projects -> two turns
# ---------------------------------------------------------------------------


def test_same_source_id_on_different_projects_stores_twice(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    first = _ingest(isolated, agent="alice", source_id="proj-x", project="p1")
    assert first["archived"] == 1
    assert "duplicate" not in first

    # Same source_id on a different project (None vs "p1") is a distinct turn.
    second = _ingest(isolated, agent="alice", source_id="proj-x", project=None)
    assert second["archived"] == 1
    assert "duplicate" not in second

    # Re-ingesting the "p1" turn is a duplicate; the None turn stands alone.
    third = _ingest(isolated, agent="alice", source_id="proj-x", project="p1")
    assert third["archived"] == 0
    assert third["duplicate"] is True

    assert len(_archive_rows(stores, "alice")) == 2
    assert len(_vector_rows(stores)) == 2


def test_degraded_vector_does_not_cross_projects(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    async def _fail_embed(text: str, task: str = "search_document") -> list[float]:
        return []

    stores["vector"].embed = _fail_embed  # type: ignore[assignment]

    # Archive row only (no vector row) under project "p1".
    first = _ingest(isolated, agent="alice", source_id="proj-y", project="p1")
    assert first["archived"] == 1
    assert len(_vector_rows(stores)) == 0

    # No vector row: the archive fallback must not match the "p1" row when the
    # retry uses project=None.
    second = _ingest(isolated, agent="alice", source_id="proj-y", project=None)
    assert second["archived"] == 1
    assert "duplicate" not in second

    assert len(_archive_rows(stores, "alice")) == 2
    assert len(_vector_rows(stores)) == 0


# ---------------------------------------------------------------------------
# (d) no source_id -> unchanged behaviour, two calls store two rows
# ---------------------------------------------------------------------------


def test_no_source_id_stores_twice(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    first = asyncio.run(
        taosmd.ingest(
            {"role": "user", "content": TEXT}, agent="alice", data_dir=str(isolated)
        )
    )
    second = asyncio.run(
        taosmd.ingest(
            {"role": "user", "content": TEXT}, agent="alice", data_dir=str(isolated)
        )
    )
    assert first["archived"] == 1 and "duplicate" not in first
    assert second["archived"] == 1 and "duplicate" not in second

    assert len(_archive_rows(stores, "alice")) == 2
    assert len(_vector_rows(stores)) == 2


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_source_id_validation(isolated):
    with pytest.raises(ValueError, match="source_id"):
        asyncio.run(
            taosmd.ingest(
                {"role": "user", "content": "x", "source_id": ""},
                agent="alice",
                data_dir=str(isolated),
            )
        )
    with pytest.raises(ValueError, match="source_id"):
        asyncio.run(
            taosmd.ingest(
                {"role": "user", "content": "x", "source_id": 7},
                agent="alice",
                data_dir=str(isolated),
            )
        )
    with pytest.raises(ValueError, match="source_id"):
        asyncio.run(
            taosmd.ingest(
                {"role": "user", "content": "x", "source_id": "x" * 513},
                agent="alice",
                data_dir=str(isolated),
            )
        )
    # exactly 512 chars is fine
    result = asyncio.run(
        taosmd.ingest(
            {"role": "user", "content": "x", "source_id": "y" * 512},
            agent="alice",
            data_dir=str(isolated),
        )
    )
    assert result["archived"] == 1


def test_invalid_source_id_creates_no_stores_or_registry_entry(isolated):
    # Validation runs before the agent registry and any store is touched, so
    # an invalid source_id for a brand-new agent leaves nothing on disk.
    assert not list(isolated.iterdir())
    for bad in ("", 7, "x" * 513):
        with pytest.raises(ValueError, match="source_id"):
            asyncio.run(
                taosmd.ingest(
                    {"role": "user", "content": "x", "source_id": bad},
                    agent="brand-new-agent",
                    data_dir=str(isolated),
                )
            )
    # No registry entry (agents.json) and no store files were created.
    assert not list(isolated.iterdir())


# ---------------------------------------------------------------------------
# (e) concurrency: 20 simultaneous ingests of the same (shelf, source_id)
# ---------------------------------------------------------------------------


def test_concurrent_same_source_id_stores_one_row(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    async def _all():
        return await asyncio.gather(
            *[
                taosmd.ingest(_turn(), agent="alice", data_dir=str(isolated))
                for _ in range(20)
            ]
        )

    results = asyncio.run(_all())

    stored = [r for r in results if not r.get("duplicate")]
    dupes = [r for r in results if r.get("duplicate")]
    assert len(stored) == 1, f"expected exactly one stored turn, got {len(stored)}"
    assert len(dupes) == 19
    assert stored[0]["archived"] == 1

    archive_id = _archive_rows(stores, "alice")[0]["id"]
    vector_id = _vector_rows(stores)[0][0]
    for r in dupes:
        assert r["archive_id"] == archive_id
        assert r["vector_id"] == vector_id

    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_vector_rows(stores)) == 1


# ---------------------------------------------------------------------------
# (f) answer_context after a retried ingest shows the turn once
# ---------------------------------------------------------------------------


def test_answer_context_after_retry_shows_turn_once(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    first = _ingest(isolated)
    assert first["archived"] == 1
    second = _ingest(isolated)
    assert second["duplicate"] is True

    out = asyncio.run(
        taosmd.answer_context(
            TEXT, agent="alice", data_dir=str(isolated), budget_tokens=100_000
        )
    )
    assert out["hits_total"] == 1, out
    assert out["context"].count(TEXT) == 1, out["context"]


# ---------------------------------------------------------------------------
# (g) sanitised role + source_id compose: dedup survives a sanitised role
# ---------------------------------------------------------------------------


def test_sanitised_role_and_source_id_compose(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    role = "u" * 600
    first = asyncio.run(
        taosmd.ingest(
            {"role": role, "content": TEXT, "source_id": "s1"},
            agent="alice",
            data_dir=str(isolated),
        )
    )
    assert first["archived"] == 1
    assert "duplicate" not in first

    second = asyncio.run(
        taosmd.ingest(
            {"role": role, "content": TEXT, "source_id": "s1"},
            agent="alice",
            data_dir=str(isolated),
        )
    )
    assert second["duplicate"] is True

    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_vector_rows(stores)) == 1

    _vid, _text, meta = _vector_rows(stores)[0]
    sanitised_role, _changed = _sanitise_field(role)
    assert meta["role"] == sanitised_role


# ---------------------------------------------------------------------------
# (h) explicit event timestamp + role + source_id compose on retry
# ---------------------------------------------------------------------------


def test_event_ts_and_source_id_compose(isolated):
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    ts = "2026-01-02T03:04:05+00:00"
    expected_ts = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp()
    role = "u" * 600
    first = asyncio.run(
        taosmd.ingest(
            {"role": role, "content": TEXT, "source_id": "evt-1", "timestamp": ts},
            agent="alice",
            data_dir=str(isolated),
        )
    )
    assert first["archived"] == 1
    assert "duplicate" not in first

    # Retry with the same (shelf, source_id) is a duplicate: nothing new is
    # written and the stored row keeps the first call's timestamp and role.
    second = asyncio.run(
        taosmd.ingest(
            {"role": role, "content": TEXT, "source_id": "evt-1", "timestamp": ts},
            agent="alice",
            data_dir=str(isolated),
        )
    )
    assert second["duplicate"] is True
    assert second["archived"] == 0

    _vid, _text, meta = _vector_rows(stores)[0]
    sanitised_role, _changed = _sanitise_field(role)
    assert meta["role"] == sanitised_role
    assert meta["timestamp"] == expected_ts
    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_vector_rows(stores)) == 1


# ---------------------------------------------------------------------------
# (l) a superseded turn stays a duplicate on retry
# ---------------------------------------------------------------------------


def test_superseded_turn_stays_a_duplicate(isolated):
    """Retrying a superseded turn's source_id reports duplicate and writes nothing.

    Supersede hides the vector row (valid_to set) but never deletes it
    (zero-loss): the raw row and the archive row stamped with source_id are
    retained. The dedup fallback finds the archive row, so the retry reports
    ``duplicate``, archives nothing new, and does not resurrect the turn in
    vector recall.
    """
    stores = asyncio.run(taosmd_api._ensure_stores(str(isolated)))
    _patch_embedder(stores)

    first = _ingest(isolated, source_id="s1")
    assert first["archived"] == 1
    assert "duplicate" not in first

    archive_id = _archive_rows(stores, "alice")[0]["id"]

    # Supersede the turn: soft-hide its vector row, retain everything.
    asyncio.run(
        taosmd.service.supersede(
            TEXT, agent="alice", force=True, data_dir=str(isolated)
        )
    )
    hidden = asyncio.run(
        taosmd.service.list_hidden(agent="alice", data_dir=str(isolated))
    )
    assert len(hidden) == 1
    assert hidden[0]["text"] == TEXT

    # Hidden from vector recall.
    found = asyncio.run(
        stores["vector"].search(TEXT, limit=5, hybrid=False, fusion="none")
    )
    assert all(h["text"] != TEXT for h in found)

    # Retry: same source_id on a superseded turn reports a duplicate, writes
    # nothing new, and does not resurrect the turn.
    second = _ingest(isolated, source_id="s1")
    assert second["duplicate"] is True
    assert second["archived"] == 0
    assert second["archive_id"] == archive_id
    assert second.get("vector_id") is None

    # Still exactly one archive row and one (hidden) vector row.
    assert len(_archive_rows(stores, "alice")) == 1
    assert len(_vector_rows(stores)) == 1
    found = asyncio.run(
        stores["vector"].search(TEXT, limit=5, hybrid=False, fusion="none")
    )
    assert all(h["text"] != TEXT for h in found)
    hidden = asyncio.run(
        taosmd.service.list_hidden(agent="alice", data_dir=str(isolated))
    )
    assert len(hidden) == 1


# ---------------------------------------------------------------------------
# (i) auth error takes precedence over a bad source_id over HTTP
# ---------------------------------------------------------------------------


def test_auth_error_wins_over_bad_source_id(tmp_path, monkeypatch):
    pytest.importorskip("jwt")
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,  # noqa: PLC0415 - imported lazily by the auth tests only
    )
    import jwt as pyjwt  # noqa: PLC0415 - imported lazily by the auth tests only

    verifier = _registry_verifier()
    bad_priv = Ed25519PrivateKey.generate()
    bad_token = pyjwt.encode(
        {"sub": "someone", "iss": REGISTRY_ISS}, bad_priv, algorithm="EdDSA"
    )
    with _verified_live_server_ctx(tmp_path, monkeypatch, verifier) as ctx:
        status, body = _post(
            ctx.url,
            {"text": TEXT, "agent": "alice", "source_id": "x" * 513},
            headers={"Authorization": f"Bearer {bad_token}"},
        )
        assert status != 400, (status, body)
        assert status in (401, 403), (status, body)
        # The body must name an auth rejection, not a source_id rejection,
        # proving auth won precedence over the malformed source_id.
        assert "registry auth" in body.get("error", ""), body


# ---------------------------------------------------------------------------
# (j) bad source_id echo is capped at 80 chars over HTTP
# ---------------------------------------------------------------------------


def test_bad_source_id_echo_is_capped(tmp_path, monkeypatch):
    pytest.importorskip("jwt")
    pytest.importorskip("cryptography")
    verifier = _registry_verifier()
    token = _mint_token("alice")
    with _verified_live_server_ctx(tmp_path, monkeypatch, verifier) as ctx:
        status, body = _post(
            ctx.url,
            {"text": TEXT, "agent": "alice", "source_id": "x" * 513},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert status == 400, (status, body)
        error = body.get("error", "")
        assert "source_id" in error
        # Cap the echoed id characters against the whole body, not only a
        # post-"got " tail: a body that never says "got " must still cap the
        # echo. The rejected id is "x"*513; at most 80 of those chars may
        # appear anywhere in the body, and the full id must never be echoed.
        assert error.count("x") <= 80, error
        assert ("x" * 513) not in error
        assert ("x" * 513) not in json.dumps(body)


# ---------------------------------------------------------------------------
# (k) ingest lock registry is bounded by weak references
# ---------------------------------------------------------------------------


def test_ingest_locks_bounded():
    from taosmd.api import _ingest_lock_for, _ingest_locks

    async def _same_key_twice():
        lock_a = await _ingest_lock_for("/tmp/taosmd-lock-test", "alice")
        lock_b = await _ingest_lock_for("/tmp/taosmd-lock-test", "alice")
        return lock_a is lock_b

    assert asyncio.run(_same_key_twice()) is True

    for i in range(1000):
        asyncio.run(_ingest_lock_for(f"/tmp/taosmd-lock-test-{i}", f"agent-{i}"))
    gc.collect()
    assert len(_ingest_locks) < 100, len(_ingest_locks)
