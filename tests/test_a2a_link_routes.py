"""The three link routes: claim, heartbeat and state (tsk-vt6ar2).

Real server, real signed tokens, real name lists. The helpers are the ones
from tests/test_a2a_delivery_rows.py. One test per point of the card.
"""

from __future__ import annotations

import base64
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

from taosmd import a2a_delivery as d
from taosmd import a2a_link as l
from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, registry_auth, service

BUS = "bus-link-routes"
KEY = Ed25519PrivateKey.generate()
OTHER_KEY = Ed25519PrivateKey.generate()
PUB_PEM = KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
ANN, BEN, CAT = "ann-2026", "ben-2026", "cat-2026"
AGENTS = {ANN: ["ann", "ann-lead"], BEN: ["ben"], CAT: ["cat"]}


def _b64(raw) -> str:
    return base64.urlsafe_b64encode(raw if isinstance(raw, bytes) else json.dumps(raw).encode()).rstrip(b"=").decode()


def _payload(agents=None, revision=10, **over) -> dict:
    agents = AGENTS if agents is None else agents
    out = {"typ": "taos-a2a-names", "iss": "taos-registry", "aud": BUS, "revision": revision, "iat": 1,
           "agents": [{"agent_id": a, "names": n} for a, n in agents.items()]}
    out.update(over)
    return out


def _signature(payload: str, key=KEY, header=None) -> dict:
    protected = _b64({"alg": "EdDSA"} if header is None else header)
    return {"protected": protected, "signature": _b64(key.sign(f"{protected}.{payload}".encode()))}


def _posted(payload, *signatures, **kw) -> dict:
    text = payload if isinstance(payload, str) else _b64(payload)
    return {"v": 1, "payload": text, "signatures": list(signatures) or [_signature(text, **kw)]}


def _token(sub, **extra) -> str:
    pem = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    return pyjwt.encode({"sub": sub, "iss": "taos-registry", **extra}, pem, algorithm="EdDSA")


def _other_key_token(sub) -> str:
    pem = OTHER_KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()).decode()
    return pyjwt.encode({"sub": sub, "iss": "taos-registry"}, pem, algorithm="EdDSA")


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    if url.endswith("grants"):
        return json.dumps({"grants": [{"canonical_id": ANN, "scope": "a2a_send"}]})
    return "[]"


class Server:
    def __init__(self, tmp_path, *, verifier=True, revoked=()):
        self.dir = str(tmp_path / "srv")
        (tmp_path / "srv").mkdir()
        self.httpd = http_server.make_server(
            "127.0.0.1", 0, data_dir=self.dir,
            verifier=registry_auth.verifier_from_url(
                "http://r", opener=lambda url, token=None: json.dumps(sorted(revoked))
                if url.endswith("revoked") else _opener(url), bus_id=BUS) if verifier else None,
            grants_verifier=registry_auth.grants_verifier_from_url("http://r", opener=_opener) if verifier else None)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        self.httpd.service_loop.run(taosmd_api.close_stores(self.dir))
        self.httpd.service_loop.close()

    def post(self, path, payload, token=None):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        return self._call(path, "POST", raw, token)

    def get(self, path, token=None):
        return self._call(path, "GET", None, token)

    def _call(self, path, method, raw, token):
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=raw, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def rows(self, agent_id):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT message_id, state, attempt FROM a2a_delivery WHERE agent_id = ? ORDER BY message_id",
                (agent_id,))]
        finally:
            db.close()

    def links(self):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT agent_id, generation, placement FROM a2a_link ORDER BY agent_id")]
        finally:
            db.close()

    def replaced(self):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT agent_id, placement FROM a2a_link_replaced ORDER BY agent_id, placement")]
        finally:
            db.close()

    def retry(self):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT agent_id, message_id, failures FROM a2a_retry ORDER BY agent_id, message_id")]
        finally:
            db.close()

    def all_rows(self):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return [tuple(r) for r in db.execute(
                "SELECT agent_id, message_id, state, attempt, reason FROM a2a_delivery ORDER BY agent_id, message_id")]
        finally:
            db.close()


def _names(srv, agents=None, revision=10):
    return srv.post("/a2a/names", _posted(_payload(agents, revision)))[0]


def _claim(srv, token, **body):
    return srv.post("/a2a/link/claim", body, token=token)


def _hand(srv, agent_id, generation, message_ids, now=None):
    """Hand rows out with a2a_link.hand_over inside a2a_transaction (the card says so).

    ``now`` defaults to well after wall-clock now, so a row a failed attempt
    put back on a retry delay is still due.
    """
    async def work():
        stores = await taosmd_api._ensure_stores(srv.dir)
        archive = stores["archive"]
        import time as _time
        t = now if now is not None else _time.time() + 100000
        return await archive.a2a_transaction(
            lambda conn: l.hand_over(conn, agent_id, generation, t, message_ids))
    return srv.httpd.service_loop.run(work())


def _write_old(srv, count):
    """Write ``count`` old bus messages the way a taOSmd without rows would."""
    ids = []
    db = sqlite3.connect(f"{srv.dir}/archive-index.db")
    with db:
        for _ in range(count):
            cur = db.execute(
                "INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path,"
                " line_number, data_json) VALUES (1.0, 'a2a', 'cat', 't', '', 'x', 0, ?)",
                (json.dumps({"from": "cat", "body": "@ben old", "thread": "t"}),))
            ids.append(cur.lastrowid)
    db.close()
    return ids


# ---------------------------------------------------------------------------
# Refusals, for each of the three routes
# ---------------------------------------------------------------------------

ROUTES = [
    ("/a2a/link/claim", {"placement": "p"}),
    ("/a2a/link/heartbeat", {"generation": 1}),
    ("/a2a/inbox/1/state", {"generation": 1, "attempt": 1, "state": "handled"}),
]


@pytest.mark.parametrize("path,body", ROUTES)
def test_no_token_is_401(tmp_path, path, body):
    with Server(tmp_path) as srv:
        assert srv.post(path, body)[0] == 401


@pytest.mark.parametrize("path,body", ROUTES)
def test_token_signed_with_another_key_is_401(tmp_path, path, body):
    with Server(tmp_path) as srv:
        assert srv.post(path, body, token=_other_key_token(ANN))[0] == 401


@pytest.mark.parametrize("path,body", ROUTES)
def test_withdrawn_agent_is_401(tmp_path, path, body):
    with Server(tmp_path, revoked=(BEN,)) as srv:
        assert srv.post(path, body, token=_token(BEN))[0] == 401


@pytest.mark.parametrize("path,body", ROUTES)
def test_without_a_verifier_is_401(tmp_path, path, body):
    with Server(tmp_path, verifier=False) as srv:
        assert srv.post(path, body, token=_token(ANN))[0] == 401


@pytest.mark.parametrize("path,body", ROUTES)
def test_a_forwarding_server_refuses(tmp_path, path, body, monkeypatch):
    class Remote:
        pass

    with Server(tmp_path) as srv:
        monkeypatch.setattr(service, "_get_remote", lambda data_dir: Remote())
        status, answer = srv.post(path, body, token=_token(ANN))
        assert (status, answer) == (400, {"error": "forwarding_server"})


@pytest.mark.parametrize("path,body", ROUTES)
def test_an_unknown_query_parameter_is_400(tmp_path, path, body):
    with Server(tmp_path) as srv:
        assert srv.post(path + "?bogus=1", body, token=_token(ANN))[0] == 400


def test_an_agent_id_in_the_body_is_never_read(tmp_path):
    """BEN's id in ANN's body: only ANN's rows and link change, BEN's stay the same."""
    with Server(tmp_path) as srv:
        _names(srv)
        ids = {}
        for who, name in ((ANN, "ann"), (BEN, "ben")):
            ids[who] = srv.post("/a2a/send", {"from": CAT, "body": f"@{name} hi", "thread": "t"},
                                token=_token(CAT))[1]["id"]
        ben_gen = _claim(srv, _token(BEN), placement="ben-place")[1]["generation"]
        _hand(srv, BEN, ben_gen, [ids[BEN]])
        ben = (srv.rows(BEN), [x for x in srv.links() if x[0] == BEN])
        assert ben == ([(ids[BEN], d.HANDED, 1)], [(BEN, ben_gen, "ben-place")])

        status, answer = _claim(srv, _token(ANN), placement="p", agent_id=BEN)
        assert status == 200
        gen = answer["generation"]
        assert (ANN, gen, "p") in srv.links()
        _hand(srv, ANN, gen, [ids[ANN]])
        beat = {"generation": gen, "busy": True, "agent_id": BEN}
        assert srv.post("/a2a/link/heartbeat", beat, token=_token(ANN)) == (200, {"ok": True})
        report = {"generation": gen, "attempt": 1, "state": "handled", "agent_id": BEN}
        # BEN's message is handed out as attempt 1 too: still no row for ANN
        assert srv.post(f"/a2a/inbox/{ids[BEN]}/state", report, token=_token(ANN)) == (404, {"error": "no_row"})
        assert srv.post(f"/a2a/inbox/{ids[ANN]}/state", report, token=_token(ANN)) == (200, {"state": "handled"})
        assert srv.rows(ANN) == [(ids[ANN], d.HANDLED, 1)]
        assert (srv.rows(BEN), [x for x in srv.links() if x[0] == BEN]) == ben


@pytest.mark.parametrize("path,body", [
    ("/a2a/link/claim", {}),
    ("/a2a/link/claim", {"placement": "p", "takeover": 1}),
    ("/a2a/link/claim", {"placement": "p", "allow_many": "yes"}),
    ("/a2a/link/claim", {"placement": "p", "start_after": True}),
    ("/a2a/link/claim", {"placement": "p", "start_after": -1}),
    ("/a2a/link/heartbeat", {}),
    ("/a2a/link/heartbeat", {"generation": 2 ** 63}),
    ("/a2a/link/heartbeat", {"generation": 1, "busy": 1}),
    ("/a2a/inbox/1/state", {"attempt": 1, "state": "handled"}),
    ("/a2a/inbox/1/state", {"generation": 1, "state": "handled"}),
    ("/a2a/inbox/1/state", {"generation": 1, "attempt": 1}),
    ("/a2a/inbox/1/state", {"generation": 1, "attempt": 1, "state": "handled", "error": 5}),
])
def test_a_missing_or_wrong_field_is_400(tmp_path, path, body):
    with Server(tmp_path) as srv:
        _names(srv)
        assert srv.post(path, body, token=_token(ANN))[0] == 400
        assert srv.links() == []


@pytest.mark.parametrize("message_id", ["x", "-1", "1x", "1" * 19, "%D9%A1", ""])
def test_an_id_that_is_no_number_is_the_same_404(tmp_path, message_id):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        assert srv.post(f"/a2a/inbox/{message_id}/state", {"generation": gen, "attempt": 1, "state": "handled"},
                        token=_token(ANN)) == (404, {"error": "no_row"})


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------

def test_not_in_the_list_is_409_and_writes_nothing(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        status, answer = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token("stranger-2026"))
        assert status == 409 and answer == {"error": "not_in_list"}
        assert srv.all_rows() == []
        assert srv.links() == []


def test_without_a_name_list_the_answer_is_the_same(tmp_path):
    with Server(tmp_path) as srv:
        status, answer = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))
        assert (status, answer) == (409, {"error": "not_in_list"})
        assert srv.all_rows() == []
        assert srv.links() == []


def test_the_same_agent_claims_once_a_list_with_its_name_arrives(tmp_path):
    with Server(tmp_path) as srv:
        assert srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[0] == 409
        _names(srv)
        status, answer = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))
        assert status == 200 and answer["generation"] >= 1
        assert srv.links() == [(ANN, answer["generation"], "p")]


def test_another_placement_is_409_then_takeover_then_replaced(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        assert srv.post("/a2a/link/claim", {"placement": "one"}, token=_token(ANN))[0] == 200
        status, answer = srv.post("/a2a/link/claim", {"placement": "two"}, token=_token(ANN))
        assert (status, answer) == (409, {"error": "other_placement"})
        assert srv.post("/a2a/link/claim", {"placement": "two", "takeover": True}, token=_token(ANN))[0] == 200
        assert srv.replaced() == [(ANN, "one")]
        status, answer = srv.post("/a2a/link/claim", {"placement": "one"}, token=_token(ANN))
        assert (status, answer) == (409, {"error": "placement_replaced"})
        assert srv.post("/a2a/link/claim", {"placement": "one", "takeover": True}, token=_token(ANN))[0] == 409


def test_the_old_generation_after_a_new_claim_is_409(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        first = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]
        second = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]
        assert second["generation"] > first["generation"]
        status, answer = srv.post("/a2a/link/heartbeat", {"generation": first["generation"]}, token=_token(ANN))
        assert (status, answer) == (409, {"error": "old_generation"})
        assert srv.post("/a2a/inbox/1/state", {"generation": first["generation"], "attempt": 1, "state": "handled"},
                        token=_token(ANN)) == (409, {"error": "old_generation"})


@pytest.mark.parametrize("placement", ["", "x" * 201, "a\nb", 5, None])
def test_a_bad_placement_has_its_own_code(tmp_path, placement):
    with Server(tmp_path) as srv:
        _names(srv)
        assert _claim(srv, _token(ANN), placement=placement) == (400, {"error": "bad_placement"})
        assert srv.links() == []


def test_too_many_is_400_with_the_count_and_allow_many_gives_200(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        for i in range(201):
            assert srv.post("/a2a/send", {"from": ANN, "body": f"@ben {i}", "thread": "t"}, token=_token(ANN))[0] == 200
        status, answer = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(BEN))
        assert (status, answer) == (400, {"error": "too_many", "count": 201})
        status, answer = srv.post("/a2a/link/claim", {"placement": "p", "allow_many": True}, token=_token(BEN))
        assert status == 200 and answer["unfinished"] == 201


def test_start_after_before_the_first_list_gives_the_old_mail(tmp_path):
    with Server(tmp_path) as srv:
        srv.httpd.service_loop.run(taosmd_api._ensure_stores(srv.dir))
        old = _write_old(srv, 2)
        _names(srv)
        status, answer = srv.post("/a2a/link/claim", {"placement": "p", "start_after": old[0]}, token=_token(BEN))
        assert status == 200 and answer["unfinished"] == 1
        assert srv.rows(BEN) == [(old[1], d.WAITING, 0)]


def test_a_refused_old_mail_claim_writes_no_new_rows(tmp_path):
    with Server(tmp_path) as srv:
        srv.httpd.service_loop.run(taosmd_api._ensure_stores(srv.dir))
        old = _write_old(srv, 202)
        _names(srv)
        # A first claim that would pull 201 old rows is refused; the rows it
        # added in the same transaction roll back with it.
        status, answer = srv.post("/a2a/link/claim", {"placement": "p", "start_after": old[0]}, token=_token(BEN))
        assert (status, answer) == (400, {"error": "too_many", "count": 201})
        assert srv.rows(BEN) == []
        assert srv.links() == []


def test_only_the_first_claim_brings_in_old_mail(tmp_path):
    """An agent that has a link gets no more old rows, whatever start_after says."""
    with Server(tmp_path) as srv:
        srv.httpd.service_loop.run(taosmd_api._ensure_stores(srv.dir))
        old = _write_old(srv, 210)
        _names(srv)
        assert _claim(srv, _token(BEN), placement="p", start_after=old[-2])[0] == 200
        before = srv.rows(BEN)
        assert before == [(old[-1], d.WAITING, 0)]
        status, answer = _claim(srv, _token(BEN), placement="p", start_after=0)
        assert status == 200 and answer["unfinished"] == 1
        assert srv.rows(BEN) == before


def test_a_channel_the_agent_may_not_read_is_not_counted_and_not_named(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        cfg.set_acl("closed", read=[ANN], data_dir=srv.dir)
        assert srv.post("/a2a/threads", {"thread": "members", "participants": [ANN]}, token=_token(ANN))[0] == 200
        for thread in ("closed", "members", "open"):
            assert srv.post("/a2a/send", {"from": ANN, "body": "@ben hi", "thread": thread}, token=_token(ANN))[0] == 200
        status, answer = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(BEN))
        assert status == 200 and answer["unfinished"] == 1
        assert set(answer) == {"generation", "unfinished", "heartbeat_s", "confirm_s"}
        assert "closed" not in json.dumps(answer) and "members" not in json.dumps(answer)


# ---------------------------------------------------------------------------
# Heartbeat
# ---------------------------------------------------------------------------

def test_heartbeat_is_ok(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]["generation"]
        assert srv.post("/a2a/link/heartbeat", {"generation": gen, "busy": True}, token=_token(ANN)) == (200, {"ok": True})
        assert srv.post("/a2a/link/heartbeat", {"generation": gen}, token=_token(ANN)) == (200, {"ok": True})


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def test_state_moves_on_and_a_late_report_is_409(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]["generation"]
        sent = srv.post("/a2a/send", {"from": CAT, "body": "@ann hi", "thread": "t"}, token=_token(CAT))[1]
        _hand(srv, ANN, gen, [sent["id"]])
        assert srv.post(f"/a2a/inbox/{sent['id']}/state", {"generation": gen, "attempt": 1, "state": "in_session"},
                        token=_token(ANN)) == (200, {"state": "in_session"})
        assert srv.post(f"/a2a/inbox/{sent['id']}/state", {"generation": gen, "attempt": 1, "state": "handled"},
                        token=_token(ANN)) == (200, {"state": "handled"})
        assert srv.post(f"/a2a/inbox/{sent['id']}/state", {"generation": gen, "attempt": 1, "state": "handled"},
                        token=_token(ANN)) == (200, {"state": "handled"})
        # A late report of attempt 1 after attempt 2: the second message is
        # handed out, its attempt 1 fails, it is handed again as attempt 2,
        # then the attempt-1 report is late.
        other = srv.post("/a2a/send", {"from": CAT, "body": "@ann again", "thread": "t"}, token=_token(CAT))[1]
        _hand(srv, ANN, gen, [other["id"]])
        assert srv.post(f"/a2a/inbox/{other['id']}/state", {"generation": gen, "attempt": 1, "state": "attempt_failed"},
                        token=_token(ANN)) == (200, {"state": "waiting"})
        _hand(srv, ANN, gen, [other["id"]])
        status, answer = srv.post(f"/a2a/inbox/{other['id']}/state", {"generation": gen, "attempt": 1, "state": "handled"},
                                  token=_token(ANN))
        assert (status, answer) == (409, {"error": "old_attempt"})


def test_a_message_of_another_agent_and_a_missing_id_are_the_same_404(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]["generation"]
        ben_mail = srv.post("/a2a/send", {"from": BEN, "body": "@ben hi", "thread": "t"}, token=_token(BEN))[1]
        one = srv.post(f"/a2a/inbox/{ben_mail['id']}/state",
                       {"generation": gen, "attempt": 1, "state": "handled"}, token=_token(ANN))
        two = srv.post("/a2a/inbox/999999/state",
                       {"generation": gen, "attempt": 1, "state": "handled"}, token=_token(ANN))
        assert one == two == (404, {"error": "no_row"})


def test_a_bad_state_is_400_and_true_as_generation_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]["generation"]
        sent = srv.post("/a2a/send", {"from": CAT, "body": "@ann hi", "thread": "t"}, token=_token(CAT))[1]
        _hand(srv, ANN, gen, [sent["id"]])
        assert srv.post(f"/a2a/inbox/{sent['id']}/state", {"generation": gen, "attempt": 1, "state": "x"},
                        token=_token(ANN)) == (400, {"error": "bad_state"})
        assert srv.post(f"/a2a/inbox/{sent['id']}/state", {"generation": True, "attempt": 1, "state": "handled"},
                        token=_token(ANN))[0] == 400


# ---------------------------------------------------------------------------
# The routes still work while another request holds an open stream
# ---------------------------------------------------------------------------

def test_the_routes_work_while_a_stream_is_open(tmp_path):
    import socket

    with Server(tmp_path) as srv:
        _names(srv)
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
        sock.sendall(b"GET /a2a/stream HTTP/1.1\r\nHost: x\r\n\r\n")
        try:
            sock.settimeout(5)
            head = sock.recv(200)
            assert b"200" in head
            gen = srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))[1]["generation"]
            assert srv.post("/a2a/link/heartbeat", {"generation": gen}, token=_token(ANN))[0] == 200
            assert srv.post("/a2a/ack", {"message_id": 1}, token=_token(ANN))[0] in (200, 400)
        finally:
            sock.close()
