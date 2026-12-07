"""Posting to a thread that has membership rows needs an active member.

Applies to ``POST /a2a/send`` and ``POST /a2a/import``. The poster is the
verified token ``sub``. A tokenless post to such a thread is 401 even in warn
mode; a verified non-member (or a removed member) is 403. Threads with no
membership rows keep their existing behaviour. Refusals write nothing.
"""

from __future__ import annotations

import json
import sqlite3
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
from taosmd import config as cfg
from taosmd import http_server, registry_auth, service
from taosmd.registry_auth import REGISTRY_ISS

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

OWNER, MEMBER, OUTSIDER = "principal-owner", "principal-member", "principal-outsider"
MEMBER_THREAD, OPEN_THREAD = "member-thread", "open-thread"


def _token(sub):
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS}, PRIV_PEM, algorithm="EdDSA")


def _post(url, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "{}")


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    return json.dumps([])


@pytest.fixture(params=["warn", "enforce"])
def srv(request, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    if request.param == "enforce":
        cfg.set_a2a_auth_enforce(True, str(data_dir))
    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=_opener, expected_iss=REGISTRY_ISS,
    )
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier)
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    httpd.service_loop.run(service.a2a_create_thread(
        thread=MEMBER_THREAD, participants=[MEMBER], agent=OWNER, data_dir=str(data_dir),
    ))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://{host}:{port}", data_dir, httpd, request.param
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


def _state(data_dir):
    out = []
    for name, table in (("archive-index.db", "archive_index"), ("archive-index.db", "a2a_import_dedup")):
        db = sqlite3.connect(str(data_dir / name))
        try:
            out.append(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        finally:
            db.close()
    return tuple(out)


def _send(base, sender, thread, token=None, body="hi"):
    return _post(f"{base}/a2a/send", {"from": sender, "body": body, "thread": thread}, token)


def _import(base, envs, token=None):
    return _post(f"{base}/a2a/import", {"envelopes": envs}, token)


def _env(sender, thread, body="hi"):
    return {"from": sender, "body": body, "thread": thread}


def test_non_member_send_is_403_and_writes_nothing(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _send(base, OUTSIDER, MEMBER_THREAD, _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_tokenless_send_to_member_thread_is_401(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _send(base, MEMBER, MEMBER_THREAD)
    assert s == 401, body
    assert _state(data_dir) == before


def test_non_member_import_is_403_and_writes_nothing(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(base, [_env(OUTSIDER, MEMBER_THREAD)], _token(OUTSIDER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_tokenless_import_to_member_thread_is_401(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(base, [_env(MEMBER, MEMBER_THREAD)])
    # The import route refuses any tokenless request first (import hardening).
    assert (s, body.get("error")) == (401, "a2a import requires a verified token")
    assert _state(data_dir) == before


def test_mixed_import_batch_refused_whole(srv):
    base, data_dir, _, _ = srv
    before = _state(data_dir)
    s, body = _import(
        base, [_env(OUTSIDER, OPEN_THREAD), _env(OUTSIDER, MEMBER_THREAD)], _token(OUTSIDER),
    )
    assert (s, body.get("error")) == (403, "not a member of this thread")
    assert _state(data_dir) == before


def test_member_send_and_import_work(srv):
    base, _, _, _ = srv
    s, body = _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))
    assert s == 200, body
    s, body = _import(base, [_env(OWNER, MEMBER_THREAD)], _token(OWNER))
    assert s == 200 and body["imported"] == 1, body


def test_open_thread_warn_mode_tokenless_send_still_accepted(srv):
    base, data_dir, _, mode = srv
    s, body = _send(base, OUTSIDER, OPEN_THREAD)
    if mode == "warn":
        assert s == 200, body
    else:
        assert s == 401, body


def test_open_thread_non_member_token_still_posts(srv):
    base, _, _, _ = srv
    s, body = _send(base, OUTSIDER, OPEN_THREAD, _token(OUTSIDER))
    assert s == 200, body


def test_removed_member_is_refused(srv):
    base, data_dir, httpd, _ = srv
    httpd.service_loop.run(service.a2a_remove_member(
        thread=MEMBER_THREAD, principal_id=MEMBER, agent=OWNER, data_dir=str(data_dir),
    ))
    before = _state(data_dir)
    s, body = _send(base, MEMBER, MEMBER_THREAD, _token(MEMBER))
    assert (s, body.get("error")) == (403, "not a member of this thread")
    s, body = _import(base, [_env(MEMBER, MEMBER_THREAD)], _token(MEMBER))
    assert s == 403, body
    assert _state(data_dir) == before


def test_warn_mode_tokenless_send_error_string(srv):
    base, _, _, mode = srv
    if mode != "warn":
        pytest.skip("enforce mode answers from the registry auth path")
    s, body = _send(base, MEMBER, MEMBER_THREAD)
    assert (s, body.get("error")) == (401, "thread posts require a verified token")
