"""Human principals on the bus come from a trusted-issuer assertion.

A verified registry token with ``principal_type="human"`` is a human. Its sub
is ``human:<user_id>`` and the message ``from`` must equal it. A human ``from``
(``human:`` prefix, or an id in the static list) needs that human's assertion
in every mode. Humans skip the grants check and the revocation feed, so the bus
caps the assertion lifetime (900 s) and requires ``aud`` to be its own id.
"""

from __future__ import annotations

import json
import sqlite3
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

BUS = "bus-under-test"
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
STATIC_HUMAN = "ctrl-session-1"


def _agent_token(sub, **extra):
    return pyjwt.encode({"sub": sub, "iss": REGISTRY_ISS, **extra}, PRIV_PEM, algorithm="EdDSA")


def _human_token(sub="human:u1", *, lifetime=300, aud=BUS, iss=REGISTRY_ISS,
                 ptype="human", omit=(), iat_skew=0):
    now = int(time.time())
    iat = now + iat_skew
    claims = {"sub": sub, "iss": iss, "principal_type": ptype,
              "iat": iat, "exp": iat + lifetime, "aud": aud}
    for k in omit:
        claims.pop(k, None)
    return pyjwt.encode(claims, PRIV_PEM, algorithm="EdDSA")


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


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    if url.endswith("revoked"):
        return json.dumps([])
    if url.endswith("grants"):
        return json.dumps({"grants": [{"canonical_id": "agent-a", "scope": "a2a_send"}]})
    return json.dumps([])


def _serve(tmp_path, monkeypatch, *, enforce, bus_id=BUS, expected_iss=REGISTRY_ISS,
           static=(), with_grants=True):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    if enforce:
        cfg.set_a2a_auth_enforce(True, str(data_dir))
    opener = _opener
    verifier = registry_auth.verifier_from_url(
        "http://reg.test", opener=opener, expected_iss=expected_iss,
        human_principal_ids=set(static), bus_id=bus_id,
    )
    grants = registry_auth.grants_verifier_from_url("http://reg.test", opener=opener) if with_grants else None
    httpd = http_server.make_server(
        "127.0.0.1", 0, data_dir=str(data_dir), verifier=verifier, grants_verifier=grants,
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


@pytest.fixture(params=["warn", "enforce"])
def srv(request, tmp_path, monkeypatch):
    httpd, t, base, data_dir = _serve(
        tmp_path, monkeypatch, enforce=(request.param == "enforce"), static=(STATIC_HUMAN,),
    )
    try:
        yield base, data_dir, request.param
    finally:
        _stop(httpd, t)


@pytest.fixture
def warn_srv(tmp_path, monkeypatch):
    httpd, t, base, data_dir = _serve(tmp_path, monkeypatch, enforce=False, static=(STATIC_HUMAN,))
    try:
        yield base, data_dir
    finally:
        _stop(httpd, t)


def _rows(data_dir):
    db = sqlite3.connect(str(data_dir / "archive-index.db"))
    try:
        return (
            db.execute("SELECT COUNT(*) FROM archive_index").fetchone()[0],
            db.execute("SELECT COUNT(*) FROM a2a_import_dedup").fetchone()[0],
        )
    finally:
        db.close()


def _send(base, sender, token=None, thread="general", body="hello"):
    return _call("POST", f"{base}/a2a/send", {"from": sender, "body": body, "thread": thread}, token)


def _import(base, sender, token=None, thread="general"):
    return _call("POST", f"{base}/a2a/import",
                 {"envelopes": [{"from": sender, "body": "hist", "thread": thread}]}, token)


# --- rule 1: the claim makes a human -------------------------------------

def test_human_assertion_posts_without_an_agent_grant(srv):
    base, data_dir, _ = srv
    s, body = _send(base, "human:u1", _human_token("human:u1"))
    assert s == 200, body
    s, body = _import(base, "human:u1", _human_token("human:u1"))
    assert s == 200, body


def test_human_claim_needs_human_prefixed_sub(srv):
    base, data_dir, _ = srv
    before = _rows(data_dir)
    s, body = _send(base, "alice", _human_token("alice"))
    assert s in (401, 403), body
    assert _rows(data_dir) == before


def test_human_from_must_equal_sub(srv):
    base, data_dir, _ = srv
    before = _rows(data_dir)
    s, body = _send(base, "human:u2", _human_token("human:u1"))
    assert s == 403, body
    s, body = _import(base, "human:u2", _human_token("human:u1"))
    assert s == 403, body
    assert _rows(data_dir) == before


# --- rule 2: a human from needs that human's assertion, warn mode included

def test_tokenless_human_from_is_401_and_writes_nothing(srv):
    base, data_dir, _ = srv
    before = _rows(data_dir)
    for sender in ("human:u1", STATIC_HUMAN):
        s, body = _send(base, sender)
        assert s == 401, (sender, body)
        s, body = _import(base, sender)
        assert s == 401, (sender, body)
    assert _rows(data_dir) == before


def test_agent_token_cannot_speak_as_a_human(srv):
    base, data_dir, _ = srv
    before = _rows(data_dir)
    for sender in ("human:u1", STATIC_HUMAN):
        s, body = _send(base, sender, _agent_token("agent-a"))
        assert s in (401, 403), (sender, body)
        s, body = _send(base, sender, _agent_token(sender))  # agent token claiming that sub
        assert s in (401, 403), (sender, body)
        s, body = _import(base, sender, _agent_token("agent-a"))
        assert s in (401, 403), (sender, body)
    assert _rows(data_dir) == before


def test_task_create_as_human_needs_the_assertion(warn_srv):
    base, data_dir = warn_srv
    payload = {"title": "t", "created_by": "human:u1"}
    s, body = _call("POST", f"{base}/tasks", payload)
    assert s == 401, body
    s, body = _call("POST", f"{base}/tasks", payload, _human_token("human:u2"))
    assert s == 403, body
    s, body = _call("POST", f"{base}/tasks", payload, _human_token("human:u1"))
    assert s == 200, body


# --- rule 3: lifetime cap and audience ------------------------------------

def test_assertion_lifetime_is_capped_at_900_seconds(warn_srv):
    base, data_dir = warn_srv
    assert _send(base, "human:u1", _human_token(lifetime=900))[0] == 200
    before = _rows(data_dir)
    s, body = _send(base, "human:u1", _human_token(lifetime=901))
    assert s == 401, body
    s, body = _import(base, "human:u1", _human_token(lifetime=3600))
    assert s == 401, body
    assert _rows(data_dir) == before


@pytest.mark.parametrize("missing", ["exp", "iat", "aud"])
def test_exp_iat_aud_are_all_required(warn_srv, missing):
    base, data_dir = warn_srv
    before = _rows(data_dir)
    s, body = _send(base, "human:u1", _human_token(omit=(missing,)))
    assert s == 401, body
    assert _rows(data_dir) == before


def test_wrong_audience_is_401(warn_srv):
    base, data_dir = warn_srv
    before = _rows(data_dir)
    for aud in ("some-other-bus", ["some-other-bus", BUS]):
        s, body = _send(base, "human:u1", _human_token(aud=aud))
        assert s == 401, (aud, body)
    assert _rows(data_dir) == before


def test_unset_bus_id_fails_closed(tmp_path, monkeypatch):
    httpd, t, base, data_dir = _serve(tmp_path, monkeypatch, enforce=False, bus_id=None)
    try:
        before = _rows(data_dir)
        s, body = _send(base, "human:u1", _human_token())
        assert s == 401, body
        assert _rows(data_dir) == before
    finally:
        _stop(httpd, t)


def test_bus_id_comes_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("TAOSMD_BUS_ID", "configured-bus")
    assert cfg.get_bus_id(str(tmp_path)) == "configured-bus"
    monkeypatch.delenv("TAOSMD_BUS_ID")
    assert cfg.get_bus_id(str(tmp_path)) is None


# --- rule 4: the static list stays, and still needs the assertion ---------

def test_static_list_id_posts_with_a_matching_assertion(srv):
    base, data_dir, _ = srv
    s, body = _send(base, STATIC_HUMAN, _human_token(STATIC_HUMAN))
    assert s == 200, body


def test_static_list_id_with_a_plain_agent_token_is_refused(srv):
    base, data_dir, _ = srv
    s, body = _send(base, STATIC_HUMAN, _agent_token(STATIC_HUMAN))
    assert s == 401, body


# --- rule 5: the claim counts only from the trusted issuer ----------------

def test_human_claim_from_another_issuer_never_counts(tmp_path, monkeypatch):
    # Even a verifier that does not pin the issuer must not honour it.
    httpd, t, base, data_dir = _serve(tmp_path, monkeypatch, enforce=False, expected_iss=None)
    try:
        before = _rows(data_dir)
        s, body = _send(base, "human:u1", _human_token(iss="some-other-issuer"))
        assert s in (401, 403), body
        assert _rows(data_dir) == before
    finally:
        _stop(httpd, t)


def test_pinned_verifier_rejects_other_issuer(warn_srv):
    base, data_dir = warn_srv
    s, body = _send(base, "human:u1", _human_token(iss="some-other-issuer"))
    assert s in (401, 403), body


# --- agent posts are unchanged --------------------------------------------

def test_agent_posts_are_unchanged(warn_srv):
    base, data_dir = warn_srv
    assert _send(base, "agent-a", _agent_token("agent-a"))[0] == 200
    assert _import(base, "agent-a", _agent_token("agent-a"))[0] == 200
    assert _send(base, "agent-a", _agent_token("agent-b"))[0] == 403  # impersonation
    assert _send(base, "agent-a")[0] == 200  # tokenless agent post, warn mode
    s, body = _send(base, "agent-c", _agent_token("agent-c"))  # no grant, warn mode
    assert s == 200, body


def test_static_list_id_needs_the_human_claim_even_with_exp_iat_aud(srv):
    base, data_dir, _ = srv
    for ptype in ("agent", None):
        tok = _human_token(STATIC_HUMAN, ptype=ptype) if ptype else _human_token(STATIC_HUMAN, omit=("principal_type",))
        s, body = _send(base, STATIC_HUMAN, tok)
        assert s == 401, (ptype, body)
    s, body = _send(base, "human:u1", _human_token("human:u1", omit=("principal_type",)))
    assert s == 401, body


# --- F1: task edge attribution ----------------------------------------------

def _new_task(base, title):
    s, body = _call("POST", f"{base}/tasks", {"title": title, "created_by": "agent-a"})
    assert s == 200, body
    return body["id"] if "id" in body else body["task"]["id"]


def test_task_edge_created_by_human_needs_the_assertion(srv):
    base, data_dir, _ = srv
    a, b = _new_task(base, "a"), _new_task(base, "b")
    payload = {"to_id": b, "type": "blocks", "created_by": "human:u1"}
    url = f"{base}/tasks/{a}/edges"
    s, body = _call("POST", url, payload)
    assert s == 401, body
    s, body = _call("POST", url, payload, _agent_token("agent-a"))
    assert s in (401, 403), body
    s, body = _call("POST", url, payload, _human_token("human:u2"))
    assert s == 403, body
    s, body = _call("GET", f"{base}/tasks/edges?from_id={a}")
    assert s == 200 and not [e for e in body.get("edges", []) if e.get("created_by") == "human:u1"], body
    s, body = _call("POST", url, payload, _human_token("human:u1"))
    assert s == 200, body


# --- F2: explicit clock leeway ---------------------------------------------

def test_small_clock_skew_is_tolerated(warn_srv):
    base, data_dir = warn_srv
    # Issuer clock 3 s and 30 s ahead of the bus.
    for skew in (3, 30):
        s, body = _send(base, "human:u1", _human_token(iat_skew=skew))
        assert s == 200, (skew, body)


def test_iat_far_in_the_future_is_401(warn_srv):
    base, data_dir = warn_srv
    before = _rows(data_dir)
    for skew in (120, 3600):
        s, body = _send(base, "human:u1", _human_token(iat_skew=skew))
        assert s == 401, (skew, body)
    s, body = _import(base, "human:u1", _human_token(iat_skew=120))
    assert s == 401, body
    assert _rows(data_dir) == before


def test_recently_expired_assertion_is_tolerated_but_old_one_is_401(warn_srv):
    base, data_dir = warn_srv
    # lifetime 300 s: minted 330 s ago expired 30 s ago; minted 420 s ago expired 120 s ago.
    s, body = _send(base, "human:u1", _human_token(iat_skew=-330))
    assert s == 200, body
    before = _rows(data_dir)
    s, body = _send(base, "human:u1", _human_token(iat_skew=-420))
    assert s == 401, body
    assert _rows(data_dir) == before


def test_lifetime_cap_still_applies_with_leeway(warn_srv):
    base, data_dir = warn_srv
    assert _send(base, "human:u1", _human_token(lifetime=901, iat_skew=3))[0] == 401


# --- F3: lookalike human ids -------------------------------------------------

LOOKALIKES = ["HUMAN:jay", "Human:jay", "\uff48uman:jay", "human\uff1ajay"]


@pytest.mark.parametrize("sender", LOOKALIKES)
def test_lookalike_human_from_is_400(srv, sender):
    base, data_dir, _ = srv
    before = _rows(data_dir)
    for tok in (None, _agent_token(sender)):
        s, body = _send(base, sender, tok)
        assert s == 400, (sender, body)
    s, body = _import(base, sender)  # tokenless import is refused outright
    assert s == 401, body
    s, body = _import(base, sender, _agent_token(sender))
    assert s == 400, body
    s, body = _call("POST", f"{base}/tasks", {"title": "t", "created_by": sender})
    assert s == 400, body
    assert _rows(data_dir) == before


def test_exact_human_prefix_is_not_a_lookalike(warn_srv):
    base, data_dir = warn_srv
    assert _send(base, "human:jay", _human_token("human:jay"))[0] == 200


# --- non-finite and non-numeric time claims ---------------------------------

def _raw_token(**overrides):
    now = int(time.time())
    claims = {"sub": "human:u1", "iss": REGISTRY_ISS, "principal_type": "human",
              "iat": now, "exp": now + 300, "aud": BUS}
    claims.update(overrides)
    return pyjwt.encode(claims, PRIV_PEM, algorithm="EdDSA")  # NaN/Infinity pass through json


_NOW = int(time.time())
BAD_TIME_CLAIMS = [
    {"exp": float("nan")},
    {"iat": float("nan"), "exp": _NOW + 300},
    {"iat": float("nan"), "exp": _NOW + 10**9},
    {"nbf": float("nan")},
    {"exp": float("inf")},
    {"iat": float("-inf")},
    {"nbf": float("-inf")},
    {"exp": True},
    {"iat": True},
    {"nbf": True},
    {"nbf": "0"},
    {"exp": "9999999999"},
]


@pytest.mark.parametrize("override", BAD_TIME_CLAIMS, ids=lambda o: repr(o))
def test_non_finite_or_non_numeric_time_claims_are_401(warn_srv, override):
    base, data_dir = warn_srv
    before = _rows(data_dir)
    s, body = _send(base, "human:u1", _raw_token(**override))
    assert s == 401, (override, body)
    s, body = _import(base, "human:u1", _raw_token(**override))
    assert s == 401, (override, body)
    assert _rows(data_dir) == before


def test_huge_integer_time_claim_is_not_a_finite_number():
    from taosmd.registry_auth import _finite_number
    assert _finite_number(10**400) is False
    assert _finite_number(-(10**400)) is False
    assert _finite_number(1_700_000_000) is True
