"""Thread membership writes require a verified registry token in every mode.

``POST /a2a/threads``, ``POST /a2a/threads/{t}/members`` and
``DELETE /a2a/threads/{t}/members/{p}`` take the actor from the token ``sub``.
No token, or no verifier configured, is 401. A bad token is 403. A body
``agent`` is optional and, when present, must equal ``sub``. Refusals write
nothing to the membership table or the archive.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

import jwt as pyjwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, registry_auth
from taosmd.registry_auth import REGISTRY_ISS

ERR_TOKEN = "a2a thread membership requires a verified token"
ERR_AGENT = "agent does not match token"

_PRIV = Ed25519PrivateKey.generate()
PRIV_PEM = _PRIV.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
).decode()
PUB_PEM = _PRIV.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode()

OWNER, OTHER, MEMBER, NEWBIE = "principal-owner", "principal-other", "principal-member", "principal-new"


def _token(sub):
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS}, PRIV_PEM, algorithm="EdDSA")


def _call(method, url, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def _make_opener(granted):
    def opener(url, token=None):
        if url.endswith("pubkey"):
            return json.dumps({"pubkey": PUB_PEM})
        if url.endswith("grants"):
            return json.dumps({"grants": [
                {"canonical_id": g, "scope": "a2a_send"} for g in granted
            ]})
        return json.dumps([])
    return opener


def _serve(tmp_path, monkeypatch, *, enforce, with_verifier, granted=None):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    if enforce:
        cfg.set_a2a_auth_enforce(True, str(data_dir))
    verifier = grants = None
    if with_verifier:
        opener = _make_opener(granted or [])
        verifier = registry_auth.verifier_from_url(
            "http://reg.test", opener=opener, expected_iss=REGISTRY_ISS,
        )
        if granted is not None:
            grants = registry_auth.grants_verifier_from_url(
                "http://reg.test", opener=opener,
            )
    httpd = http_server.make_server(
        "127.0.0.1", 0, data_dir=str(data_dir),
        verifier=verifier, grants_verifier=grants,
    )
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, t, f"http://{host}:{port}", data_dir


def _stop(httpd, t):
    httpd.shutdown()
    httpd.server_close()
    t.join(timeout=5)
    httpd.service_loop.close()


@pytest.fixture(params=["warn", "enforce", "no_verifier"])
def srv(request, tmp_path, monkeypatch):
    mode = request.param
    httpd, t, base, data_dir = _serve(
        tmp_path, monkeypatch,
        enforce=(mode == "enforce"), with_verifier=(mode != "no_verifier"),
    )
    try:
        yield base, data_dir
    finally:
        _stop(httpd, t)


@pytest.fixture
def warn_srv(tmp_path, monkeypatch):
    httpd, t, base, data_dir = _serve(tmp_path, monkeypatch, enforce=False, with_verifier=True)
    try:
        yield base, data_dir
    finally:
        _stop(httpd, t)


@pytest.fixture
def grant_srv(tmp_path, monkeypatch):
    httpd, t, base, data_dir = _serve(
        tmp_path, monkeypatch, enforce=False, with_verifier=True, granted=[OWNER],
    )
    try:
        yield base, data_dir
    finally:
        _stop(httpd, t)


def _state(data_dir):
    """(membership rows, archive index rows); zero when a store is not created yet."""
    out = []
    for name, table in (("a2a-membership.db", "SELECT COUNT(*) FROM a2a_membership"),
                        ("archive-index.db", "SELECT COUNT(*) FROM archive_index")):
        p = data_dir / name
        if not p.exists():
            out.append(0)
            continue
        db = sqlite3.connect(str(p))
        try:
            try:
                out.append(db.execute(table).fetchone()[0])
            except sqlite3.OperationalError:
                out.append(0)
        finally:
            db.close()
    return tuple(out)


def _create(base, thread="thr", token=None, agent=OWNER):
    body = {"thread": thread, "participants": [MEMBER]}
    if agent is not None:
        body["agent"] = agent
    return _call("POST", f"{base}/a2a/threads", body, token)


def _add(base, thread="thr", token=None, agent=OWNER, who=NEWBIE):
    body = {"principal_id": who}
    if agent is not None:
        body["agent"] = agent
    return _call("POST", f"{base}/a2a/threads/{thread}/members", body, token)


def _remove(base, thread="thr", token=None, agent=OWNER, who=MEMBER):
    body = {} if agent is None else {"agent": agent}
    return _call("DELETE", f"{base}/a2a/threads/{thread}/members/{urllib.parse.quote(who, safe='')}", body, token)


def test_tokenless_create_is_401_and_writes_nothing(srv):
    base, data_dir = srv
    before = _state(data_dir)
    s, body = _create(base)
    assert (s, body.get("error")) == (401, ERR_TOKEN)
    assert _state(data_dir) == before


def test_tokenless_add_is_401_and_writes_nothing(srv):
    base, data_dir = srv
    before = _state(data_dir)
    s, body = _add(base)
    assert (s, body.get("error")) == (401, ERR_TOKEN)
    assert _state(data_dir) == before


def test_tokenless_remove_is_401_and_writes_nothing(srv):
    base, data_dir = srv
    before = _state(data_dir)
    s, body = _remove(base)
    assert (s, body.get("error")) == (401, ERR_TOKEN)
    assert _state(data_dir) == before


def test_forged_create_without_token_refused(srv):
    base, data_dir = srv
    before = _state(data_dir)
    s, body = _create(base, thread="general", agent=OTHER)
    assert s == 401, body
    assert _state(data_dir) == before


def test_invalid_token_is_403(warn_srv):
    base, data_dir = warn_srv
    before = _state(data_dir)
    for call in (_create, _add, _remove):
        s, body = call(warn_srv[0], token="not-a-jwt")
        assert s == 403, (call.__name__, body)
    assert _state(data_dir) == before


def test_forged_create_with_other_token_is_403(warn_srv):
    base, data_dir = warn_srv
    before = _state(data_dir)
    s, body = _create(base, agent=OWNER, token=_token(OTHER))
    assert (s, body.get("error")) == (403, ERR_AGENT)
    assert _state(data_dir) == before


def test_body_agent_owner_with_other_sub_cannot_add(warn_srv):
    base, data_dir = warn_srv
    assert _create(base, token=_token(OWNER))[0] == 200
    before = _state(data_dir)
    s, body = _add(base, agent=OWNER, token=_token(OTHER))
    assert (s, body.get("error")) == (403, ERR_AGENT)
    assert _state(data_dir) == before


def test_body_agent_owner_with_other_sub_cannot_remove(warn_srv):
    base, data_dir = warn_srv
    assert _create(base, token=_token(OWNER))[0] == 200
    before = _state(data_dir)
    s, body = _remove(base, agent=OWNER, token=_token(OTHER))
    assert (s, body.get("error")) == (403, ERR_AGENT)
    assert _state(data_dir) == before


def test_non_owner_token_cannot_add_even_without_body_agent(warn_srv):
    base, data_dir = warn_srv
    assert _create(base, token=_token(OWNER))[0] == 200
    before = _state(data_dir)
    s, body = _add(base, agent=None, token=_token(OTHER))
    assert s == 403, body
    s, body = _add(base, agent=OTHER, token=_token(OTHER))
    assert s == 403, body
    assert _state(data_dir) == before


def test_owner_token_create_add_remove_work(warn_srv):
    base, _ = warn_srv
    tok = _token(OWNER)
    s, body = _create(base, token=tok)
    assert s == 200 and body["created"] is True, body
    s, body = _add(base, token=tok)
    assert s == 200 and body["added"] is True, body
    s, body = _remove(base, token=tok)
    assert s == 200 and body["removed"] is True, body


def test_actor_is_token_sub_when_body_agent_omitted(warn_srv):
    base, _ = warn_srv
    s, body = _create(base, agent=None, token=_token(OWNER))
    assert s == 200, body
    owners = [m["principal_id"] for m in body["active_members"] if m["role"] == "owner"]
    assert owners == [OWNER]


def test_token_without_grant_is_403_like_send(grant_srv):
    base, data_dir = grant_srv
    before = _state(data_dir)
    s, body = _create(base, agent=OTHER, token=_token(OTHER))
    assert s == 403 and "grant" in body.get("error", ""), body
    assert _state(data_dir) == before
    assert _create(base, token=_token(OWNER))[0] == 200


def test_owner_without_body_agent_can_create_add_and_remove(warn_srv):
    base, data_dir = warn_srv
    tok = _token(OWNER)
    assert _create(base, agent=None, token=tok)[0] == 200
    s, b = _add(base, agent=None, token=tok)
    assert s == 200 and b["added"] is True, b
    s, b = _remove(base, agent=None, token=tok)
    assert s == 200 and b["removed"] is True, b


def test_owner_cannot_remove_self_and_thread_stays_closed(warn_srv):
    base, data_dir = warn_srv
    tok = _token(OWNER)
    assert _create(base, token=tok)[0] == 200
    assert _remove(base, token=tok, who=OWNER)[0] != 200
    assert _remove(base, token=tok, who=MEMBER)[0] == 200
    s, _b = _call("GET", f"{base}/a2a/threads/thr/members", None, _token(OTHER))
    assert s in (401, 403, 404)


def test_member_cannot_add_or_remove_and_nothing_is_written(warn_srv):
    base, data_dir = warn_srv
    assert _create(base, token=_token(OWNER))[0] == 200
    mt = _token(MEMBER)
    before = _state(data_dir)
    assert _add(base, agent=None, token=mt)[0] == 403
    assert _remove(base, agent=None, token=mt, who=OWNER)[0] == 403
    assert _state(data_dir) == before
