"""Enforce-mode READ auth gate for the A2A bus.

With a registry verifier configured and ``a2a_auth_enforce`` on, every
``GET /a2a/...`` read route (admin routes excepted, they have their own gate)
needs a verified token: 401 with none, 403 for a token that fails
verification or an agent without an active ``a2a_receive`` grant, and a
verified human assertion is accepted without the grant. Warn mode and
standalone (no verifier) leave reads open.
"""

from __future__ import annotations

import json
import logging
import threading
import time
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
from taosmd import http_server, registry_auth
from taosmd.registry_auth import REGISTRY_ISS

BUS = "bus-read-gate"
GRANTED = "agent-granted"
UNGRANTED = "agent-ungranted"
HUMAN = "human:u1"


def _pem(priv):
    return (
        priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode(),
        priv.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode(),
    )


PRIV_PEM, PUB_PEM = _pem(Ed25519PrivateKey.generate())
OTHER_PRIV_PEM, _ = _pem(Ed25519PrivateKey.generate())


def _agent_token(sub, key=PRIV_PEM, **extra):
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS, **extra}, key, algorithm="EdDSA")


def _human_token(sub=HUMAN, *, lifetime=300, aud=BUS, iat_skew=0):
    iat = int(time.time()) + iat_skew
    claims = {"sub": sub, "iss": REGISTRY_ISS, "principal_type": "human",
              "iat": iat, "exp": iat + lifetime, "aud": aud}
    return pyjwt.encode(claims, PRIV_PEM, algorithm="EdDSA")


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    if url.endswith("revoked"):
        return json.dumps([])
    if url.endswith("grants"):
        return json.dumps({"grants": [
            {"canonical_id": GRANTED, "scope": "a2a_receive"},
            {"canonical_id": UNGRANTED, "scope": "a2a_send"},
            {"canonical_id": "agent-granted-2", "scope": "a2a_receive"},
        ]})
    return json.dumps([])


def _get(url, token=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        resp = urllib.request.urlopen(req, timeout=10)
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode() or "{}")
        except ValueError:
            body = {}
        return exc.code, body
    try:
        status = resp.status
        if "text/event-stream" in resp.headers.get("Content-Type", ""):
            return status, {}
        return status, json.loads(resp.read().decode() or "{}")
    finally:
        resp.close()


@pytest.fixture
def make_srv(tmp_path, monkeypatch):
    started = []

    def _make(*, enforce, verifier=True, grants=True):
        data_dir = tmp_path / f"data{len(started)}"
        data_dir.mkdir()
        monkeypatch.setattr(taosmd_api, "_stores_cache", {})
        if enforce:
            cfg.set_a2a_auth_enforce(True, str(data_dir))
        ver = gr = None
        if verifier:
            ver = registry_auth.verifier_from_url(
                "http://reg.test", opener=_opener, expected_iss=REGISTRY_ISS, bus_id=BUS,
            )
            if grants:
                gr = registry_auth.grants_verifier_from_url("http://reg.test", opener=_opener)
        httpd = http_server.make_server(
            "127.0.0.1", 0, data_dir=str(data_dir), verifier=ver, grants_verifier=gr,
        )
        httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
        host, port = httpd.server_address[:2]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        started.append((httpd, t))
        return f"http://{host}:{port}"

    yield _make
    for httpd, t in started:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)
        httpd.service_loop.close()


# Every in-scope read route (admin excluded). Query strings keep the handlers
# happy so a passing gate gives 200, not 400.
OPEN_ROUTES = [
    "/a2a/channels",
    "/a2a/census",
    "/a2a/members?channel=general",
    "/a2a/messages",
    "/a2a/mentions",
    "/a2a/inbox",
    "/a2a/inbox/unhandled",
    "/a2a/stream",
    "/a2a/threads",
    "/a2a/threads/general/messages",
    "/a2a/threads/general/members",
    "/a2a/threads/general",
]
RECEIPT_ROUTES = [
    "/a2a/messages/1/receipts",
    "/a2a/receipts?message_id=1&agent=x",
]
ALL_ROUTES = OPEN_ROUTES + RECEIPT_ROUTES


def _passed_gate(status, body):
    err = str(body.get("error", ""))
    return not err.startswith("a2a read")


@pytest.mark.parametrize("route", ALL_ROUTES)
def test_enforce_no_token_is_401(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route)
    assert status == 401
    assert body == {"error": "a2a read: missing Bearer token"}


@pytest.mark.parametrize("route", ALL_ROUTES)
def test_enforce_forged_token_is_403(make_srv, route):
    base = make_srv(enforce=True)
    forged = _agent_token(GRANTED, key=OTHER_PRIV_PEM)
    status, body = _get(base + route, forged)
    assert status == 403
    assert str(body["error"]).startswith("a2a read")


def test_enforce_garbage_token_is_403(make_srv):
    base = make_srv(enforce=True)
    status, _ = _get(base + "/a2a/messages", "not-a-jwt")
    assert status == 403


@pytest.mark.parametrize("route", ALL_ROUTES)
def test_enforce_token_without_receive_grant_is_403(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route, _agent_token(UNGRANTED))
    assert status == 403
    assert str(body["error"]).startswith("a2a read")


@pytest.mark.parametrize("route", OPEN_ROUTES)
def test_enforce_token_with_receive_grant_is_200(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route, _agent_token(GRANTED))
    assert status == 200, body


@pytest.mark.parametrize("route", RECEIPT_ROUTES)
def test_enforce_granted_token_passes_gate_on_receipt_routes(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route, _agent_token(GRANTED))
    assert _passed_gate(status, body), (status, body)


@pytest.mark.parametrize("route", OPEN_ROUTES)
def test_enforce_human_assertion_is_200_without_grant(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route, _human_token())
    assert status == 200, body


def test_enforce_human_assertion_is_200_with_no_grants_verifier(make_srv):
    base = make_srv(enforce=True, grants=False)
    status, _ = _get(base + "/a2a/messages", _human_token())
    assert status == 200


@pytest.mark.parametrize(
    "token_kwargs",
    [{"iat_skew": -4000}, {"aud": "some-other-bus"}, {"lifetime": 5000}],
    ids=["expired", "wrong-aud", "too-long"],
)
@pytest.mark.parametrize("route", ["/a2a/messages", "/a2a/stream", "/a2a/threads"])
def test_enforce_bad_human_assertion_is_401(make_srv, route, token_kwargs):
    base = make_srv(enforce=True)
    status, body = _get(base + route, _human_token(**token_kwargs))
    assert status == 401
    assert "registry auth" in body["error"] or "a2a read" in body["error"]


def test_agent_without_grant_still_ok_when_no_grants_verifier(make_srv):
    base = make_srv(enforce=True, grants=False)
    status, _ = _get(base + "/a2a/messages", _agent_token(UNGRANTED))
    assert status == 200


@pytest.mark.parametrize("route", ALL_ROUTES)
def test_warn_forged_token_is_403(make_srv, route):
    base = make_srv(enforce=False)
    status, body = _get(base + route, _agent_token(GRANTED, key=OTHER_PRIV_PEM))
    assert status == 403
    assert str(body["error"]).startswith("a2a read")


@pytest.mark.parametrize("route", ["/a2a/messages", "/a2a/stream", "/a2a/threads"])
def test_warn_bad_human_assertion_is_401(make_srv, route):
    base = make_srv(enforce=False)
    status, body = _get(base + route, _human_token(aud="some-other-bus"))
    assert status == 401
    assert "a2a read" in body["error"]


@pytest.mark.parametrize("route", ALL_ROUTES)
def test_warn_no_token_is_200_and_logs(make_srv, route, caplog):
    base = make_srv(enforce=False)
    with caplog.at_level(logging.WARNING, logger="taosmd.http_server"):
        status, body = _get(base + route)
    assert _passed_gate(status, body), (status, body)
    assert status != 401 or "a2a read" not in str(body)
    assert any("a2a read" in r.getMessage() and r.levelno == logging.WARNING
               for r in caplog.records)


def test_warn_mode_open_routes_return_200(make_srv):
    base = make_srv(enforce=False)
    for route in OPEN_ROUTES:
        if route in ("/a2a/mentions", "/a2a/inbox", "/a2a/inbox/unhandled"):
            continue  # those routes carry their own per-handler token rule
        status, body = _get(base + route)
        assert status == 200, (route, body)


def test_warn_ungranted_token_is_200(make_srv):
    base = make_srv(enforce=False)
    status, _ = _get(base + "/a2a/messages", _agent_token(UNGRANTED))
    assert status == 200


@pytest.mark.parametrize("route", ["/a2a/channels", "/a2a/messages", "/a2a/threads",
                                   "/a2a/census", "/a2a/threads/general/messages"])
def test_no_verifier_enforce_reads_stay_open(make_srv, route):
    base = make_srv(enforce=True, verifier=False)
    status, body = _get(base + route)
    assert status == 200, body


@pytest.mark.parametrize("route", [
    "/a2a/messages/",
    "/a2a/threads/",
    "/a2a/stream/",
    "/a2a/channels/",
    "/a2a/threads/general/messages/",
    "/a2a/%6dessages",
    "/a2a/%63hannels",
    "/a2a/threads/general%2Fmessages",
    "/a2a/threads/gen%65ral/messages",
    "/a2a/threads/%67eneral/members",
    "/a2a/messages/1%2Freceipts",
    "/a2a/messages//",
    "/a2a/%2e%2e/a2a/messages",
    "/a2a/%61dmin/channel-acl",
])
def test_enforce_trailing_slash_and_encoded_variants_are_401(make_srv, route):
    base = make_srv(enforce=True)
    status, body = _get(base + route)
    assert status == 401, (route, status, body)


def test_enforce_trailing_slash_with_valid_token_is_200(make_srv):
    base = make_srv(enforce=True)
    status, _ = _get(base + "/a2a/messages/", _agent_token(GRANTED))
    assert status == 200


def test_admin_route_not_gated_by_read_gate(make_srv):
    base = make_srv(enforce=True)
    status, body = _get(base + "/a2a/admin/channel-acl?channel=general")
    # The admin gate answers (admin token is unset, so it fails closed), not
    # the read gate.
    assert not str(body.get("error", "")).startswith("a2a read")
    assert status in (200, 400, 401, 403)


def test_non_a2a_routes_unaffected(make_srv):
    base = make_srv(enforce=True)
    status, _ = _get(base + "/health")
    assert status == 200


def test_member_token_reads_member_thread(make_srv, tmp_path):
    base = make_srv(enforce=True)
    # Create the thread as GRANTED (verified token sub becomes the owner).
    req = urllib.request.Request(
        base + "/a2a/threads",
        data=json.dumps({"thread": "private-t", "participants": [GRANTED]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {_agent_token(GRANTED)}"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=10).close()
    status, _ = _get(base + "/a2a/threads/private-t/messages", _agent_token(GRANTED))
    assert status == 200
    # A different verified, granted reader is not a member.
    extra = _agent_token("agent-granted-2")
    status, _ = _get(base + "/a2a/threads/private-t/messages", extra)
    assert status == 403
