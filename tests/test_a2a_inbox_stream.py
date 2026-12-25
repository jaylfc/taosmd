"""GET /a2a/inbox/stream: one agent's own mail, handed out and retried (tsk-tsktju).

Real server, real signed tokens, real name lists. Helpers from
tests/test_a2a_link_routes.py. One test per point of the card.
"""

from __future__ import annotations

import json
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

from tests.test_a2a_link_routes import (  # noqa: E402
    ANN,
    BEN,
    BUS,
    CAT,
    Server,
    _claim,
    _names,
    _opener,
    _token,
)
from taosmd import a2a_delivery as d  # noqa: E402
from taosmd import a2a_link as l  # noqa: E402
from taosmd import config as cfg  # noqa: E402
from taosmd import http_server, registry_auth, service  # noqa: E402


# ---------------------------------------------------------------------------
# SSE client for the inbox stream
# ---------------------------------------------------------------------------


class RevocableServer(Server):
    """A server whose verifier refreshes revocations every ``refresh`` seconds.

    The link-routes Server caches the revocation set for 300 s, so a withdrawn
    token is not seen. This builds its own verifier with a short interval and a
    mutable revoked list, so a test can withdraw a token and have the stream's
    next identity check see it.
    """

    def __init__(self, tmp_path, *, revoked=None, refresh=0.2):
        self.dir = str(tmp_path / "srv")
        (tmp_path / "srv").mkdir()
        self.revoked = [] if revoked is None else revoked
        verifier = registry_auth.verifier_from_url(
            "http://r",
            opener=lambda url, token=None: json.dumps(sorted(self.revoked))
            if url.endswith("revoked") else _opener(url),
            bus_id=BUS, refresh_interval=refresh,
        )
        grants = registry_auth.grants_verifier_from_url("http://r", opener=_opener)
        self.httpd = http_server.make_server(
            "127.0.0.1", 0, data_dir=self.dir,
            verifier=verifier, grants_verifier=grants,
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()


class GrantServer(Server):
    """A server whose grants feed a test can mutate while it runs.

    ``grants`` is the live list the feed returns; the grants verifier
    re-reads it on every check (refresh interval 0), so a test can add or
    take a grant while the stream is open and have the next check see it.
    ``enforce`` turns ``a2a_auth_enforce`` on; ``grants_down`` makes the
    feed raise, so the grant cannot be checked.
    """

    def __init__(self, tmp_path, *, grants=None, enforce=False, grants_down=False):
        self.dir = str(tmp_path / "srv")
        (tmp_path / "srv").mkdir()
        self.grants = [] if grants is None else list(grants)
        self.grants_down = grants_down
        if enforce:
            cfg.set_a2a_auth_enforce(True, self.dir)
        verifier = registry_auth.verifier_from_url(
            "http://r", opener=lambda url, token=None: _opener(url), bus_id=BUS,
        )

        def grants_opener(url, token=None):
            if self.grants_down:
                raise OSError("grants feed boom")
            return json.dumps({"grants": list(self.grants)})

        grants_verifier = registry_auth.grants_verifier_from_url(
            "http://r", opener=grants_opener, refresh_interval=0.0,
        )
        self.httpd = http_server.make_server(
            "127.0.0.1", 0, data_dir=self.dir,
            verifier=verifier, grants_verifier=grants_verifier,
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()


class InboxStream:
    """An open GET /a2a/inbox/stream, read in a thread until it is closed."""

    def __init__(self, srv, generation, token=None, query="", check=15.0):
        self.frames: list[dict] = []
        self.id_lines: list[int] = []
        self.arrived: dict[int, float] = {}
        self.status = 0
        self.ended = False
        self.raw = b""
        self._news = threading.Condition()
        self._keepalives = 0
        host, port = "127.0.0.1", srv.port
        query = f"generation={generation}" + (f"&{query}" if query else "")
        head = f"GET /a2a/inbox/stream?{query} HTTP/1.1\r\nHost: {host}:{port}\r\n"
        if token:
            head += f"Authorization: Bearer {token}\r\n"
        head += "Accept: text/event-stream\r\n"
        self._sock = socket.create_connection((host, port), timeout=20)
        self._sock.sendall((head + "\r\n").encode())
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        try:
            with self._sock.makefile("rb") as lines:
                status_line = lines.readline()
                self.raw += status_line
                status = int(status_line.split()[1])
                for line in lines:
                    self.raw += line
                    if line == b"\r\n":
                        break
                with self._news:
                    self.status = status
                    self._news.notify_all()
                for line in lines:
                    self.raw += line
                    with self._news:
                        if line.startswith(b"id: "):
                            self.id_lines.append(int(line[4:]))
                        elif line.startswith(b"data: "):
                            msg = json.loads(line[6:])
                            self.frames.append(msg)
                            self.arrived[msg["id"]] = time.monotonic()
                        elif line.startswith(b": keepalive"):
                            self._keepalives += 1
                        self._news.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._news:
                self.ended = True
                self._news.notify_all()

    def _until(self, done, timeout):
        with self._news:
            return self._news.wait_for(done, timeout)

    def answer(self, timeout=10.0):
        self._until(lambda: self.status, timeout)
        return self.status

    def got(self, message_id, timeout=5.0):
        return self._until(lambda: message_id in self.arrived, timeout)

    def count(self, n, timeout=30.0):
        self._until(lambda: len(self.frames) >= n, timeout)
        return len(self.frames)

    def idle(self, timeout=10.0):
        assert self._until(lambda: self._keepalives, timeout), self.status
        return self

    def ended_within(self, timeout=5.0):
        return self._until(lambda: self.ended, timeout)

    @property
    def ids(self):
        return [f["id"] for f in self.frames]

    def close(self):
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()
        self._thread.join(timeout=5)


def _open(srv, generation, token=None, **kw):
    return InboxStream(srv, generation, token=token, **kw)


def _send(srv, frm, body, thread="t", token=None):
    return srv.post("/a2a/send", {"from": frm, "body": body, "thread": thread},
                    token=token or _token(CAT))[1]["id"]


ADMIN_TOKEN = "admin-token-for-stream-tests"


@pytest.fixture(autouse=True)
def _admin_token(monkeypatch):
    """The admin surface needs a configured admin token (it fails closed).

    The token is read once when the handler class is built, so it is set here
    (autouse) before any test opens a Server.
    """
    monkeypatch.setenv("TAOSMD_ADMIN_TOKEN", ADMIN_TOKEN)


def _admin_post(srv, path, payload):
    """An admin-surface call (the admin Bearer token, not a registry JWT)."""
    raw = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{srv.port}{path}", data=raw,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {ADMIN_TOKEN}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _rows(srv, agent):
    db = sqlite3.connect(f"{srv.dir}/archive-index.db")
    try:
        return [tuple(r) for r in db.execute(
            "SELECT message_id, state, attempt, possible_repeat FROM a2a_delivery "
            "WHERE agent_id = ? ORDER BY message_id", (agent,))]
    finally:
        db.close()


def _bulk_rows(srv, agent, count):
    """Write ``count`` bus messages and delivery rows for ``agent`` directly."""
    ids = []
    db = sqlite3.connect(f"{srv.dir}/archive-index.db")
    with db:
        for i in range(count):
            cur = db.execute(
                "INSERT INTO archive_index (timestamp, event_type, agent_name, app_id,"
                " summary, file_path, line_number, data_json) VALUES (?, 'a2a', 'cat',"
                " 't', '', 'x', 0, ?)",
                (1.0 + i, json.dumps({"from": CAT, "body": f"@{agent.split('-')[0]} bulk {i}",
                                      "thread": "t"})),
            )
            ids.append(cur.lastrowid)
        db.executemany(
            "INSERT OR IGNORE INTO a2a_delivery (agent_id, message_id, reason, created_at)"
            " VALUES (?, ?, 'mention', 1.0)",
            [(agent, mid) for mid in ids],
        )
    db.close()
    return ids


def _set_next_try(srv, agent, message_id, value):
    db = sqlite3.connect(f"{srv.dir}/archive-index.db")
    with db:
        db.execute("UPDATE a2a_delivery SET next_try_at = ? WHERE agent_id = ? AND message_id = ?",
                   (value, agent, message_id))
    db.close()


def _wake(srv):
    """Bump the write signal so a stream blocked in wait() wakes and re-checks.

    A closed client is only noticed by the stream at its next write; without
    this wake a stream blocked in ``signal.wait`` would run into the next test
    and hit a closed service loop.
    """
    async def work():
        stores = await service._api._ensure_stores(srv.dir)
        stores["archive"].a2a_written.bump()
    srv.httpd.service_loop.run(work())


def _fast_check(monkeypatch, value=0.2):
    monkeypatch.setattr(http_server, "_LINK_TOKEN_CHECK_SECONDS", value, raising=False)


# ---------------------------------------------------------------------------
# Refusals, before any stream byte
# ---------------------------------------------------------------------------


def test_no_token_is_401(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        srv.post("/a2a/link/claim", {"placement": "p"}, token=_token(ANN))
        assert srv.get("/a2a/inbox/stream?generation=1")[0] == 401


def test_bad_token_is_401(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        assert srv.get("/a2a/inbox/stream?generation=1", token="not-a-jwt")[0] == 401


def test_withdrawn_agent_is_401(tmp_path):
    with Server(tmp_path, revoked=(BEN,)) as srv:
        _names(srv)
        assert srv.get("/a2a/inbox/stream?generation=1", token=_token(BEN))[0] == 401


def test_without_a_verifier_is_401(tmp_path):
    with Server(tmp_path, verifier=False) as srv:
        _names(srv)
        assert srv.get("/a2a/inbox/stream?generation=1", token=_token(ANN))[0] == 401


def test_a_forwarding_server_is_400(tmp_path, monkeypatch):
    class Remote:
        pass

    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        monkeypatch.setattr(service, "_get_remote", lambda data_dir: Remote())
        assert srv.get("/a2a/inbox/stream?generation=1", token=_token(ANN))[0] == 400


def test_a_parameter_that_is_not_generation_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get("/a2a/inbox/stream?bogus=1&generation=1", token=_token(ANN))[0] == 400


def test_an_agent_id_of_another_agent_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get(f"/a2a/inbox/stream?generation=1&agent_id={BEN}",
                       token=_token(ANN))[0] == 400


def test_a_consumer_of_another_agent_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get(f"/a2a/inbox/stream?generation=1&consumer={BEN}",
                       token=_token(ANN))[0] == 400


def test_a_missing_generation_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get("/a2a/inbox/stream", token=_token(ANN))[0] == 400


def test_a_bad_generation_is_400(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get("/a2a/inbox/stream?generation=x", token=_token(ANN))[0] == 400
        assert srv.get("/a2a/inbox/stream?generation=-1", token=_token(ANN))[0] == 400


def test_an_old_generation_is_409(tmp_path):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        assert srv.get(f"/a2a/inbox/stream?generation={gen + 99}",
                       token=_token(ANN)) == (409, {"error": "old_generation"})


# ---------------------------------------------------------------------------
# Handing out and retrying
# ---------------------------------------------------------------------------


def test_all_990_in_order_each_once(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p", allow_many=True)[1]["generation"]
        ids = _bulk_rows(srv, ANN, 990)
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        # The stream hands at most MAX_OPEN rows at a time; each report frees a
        # place, so report as frames arrive until all 990 have been sent.
        reported = set()
        deadline = time.monotonic() + 50
        while len(stream.frames) < 990 and time.monotonic() < deadline:
            for f in stream.frames:
                if f["id"] not in reported:
                    reported.add(f["id"])
                    srv.post(f"/a2a/inbox/{f['id']}/state",
                             {"generation": gen, "attempt": f["attempt"], "state": "handled"},
                             token=_token(ANN))
            stream.count(len(reported) + 1, timeout=2)
        assert len(stream.frames) == 990, f"only {len(stream.frames)} frames arrived"
        assert stream.ids == ids  # in order, oldest first
        # Each once: report every id a second time and no new frame arrives.
        for mid in ids[:50]:
            srv.post(f"/a2a/inbox/{mid}/state",
                     {"generation": gen, "attempt": 1, "state": "handled"},
                     token=_token(ANN))
        time.sleep(0.5)
        assert len(stream.frames) == 990
        handed = [r for r in _rows(srv, ANN) if r[1] == d.HANDED]
        assert len(handed) <= l.MAX_OPEN
        stream.close()


def test_20_not_confirmed_blocks_21(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p", allow_many=True)[1]["generation"]
        ids = _bulk_rows(srv, ANN, 25)
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        stream.count(20, timeout=30)
        assert stream.ids == ids[:20]
        assert ids[20] not in stream.arrived
        # one report frees a place: number 21 comes.
        assert srv.post(f"/a2a/inbox/{ids[0]}/state",
                        {"generation": gen, "attempt": 1, "state": "handled"},
                        token=_token(ANN))[0] == 200
        assert stream.got(ids[20], timeout=10)
        stream.close()


def test_a_message_sent_while_waiting_arrives_in_under_one_second(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        mid = _send(srv, CAT, "@ann live", token=_token(CAT))
        t0 = time.monotonic()
        assert stream.got(mid, timeout=5)
        assert time.monotonic() - t0 < 1.0
        stream.close()


def test_unconfirmed_comes_again_with_attempt_2(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann retry", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(mid, timeout=5)
        # Not confirmed: move the clock on (next_try_at back) and it comes again.
        # A second frame for the same id: count frames, not arrivals.
        _set_next_try(srv, ANN, mid, time.time() - 1)
        assert stream._until(lambda: len(stream.frames) >= 2, 10), "the message did not come again"
        frames = [f for f in stream.frames if f["id"] == mid]
        assert len(frames) == 2
        assert frames[1]["attempt"] == 2
        assert frames[1]["possible_repeat"] is True
        stream.close()


def test_a_new_claim_ends_the_old_stream(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        old = _open(srv, gen, token=_token(ANN))
        assert old.answer() == 200
        # A new claim with the same placement bumps the generation and wakes
        # the waiting old stream, which ends at once.
        gen2 = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        assert gen2 != gen
        assert old.ended_within(1.0), "the old stream did not end after a new claim"
        mid = _send(srv, CAT, "@ann new", token=_token(CAT))
        new = _open(srv, gen2, token=_token(ANN))
        assert new.answer() == 200
        assert new.got(mid, timeout=5)
        new.close()
        _wake(srv)
        old.close()


def test_a_second_stream_ends_the_first(tmp_path, monkeypatch):
    _fast_check(monkeypatch)
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        first = _open(srv, gen, token=_token(ANN))
        assert first.answer() == 200
        second = _open(srv, gen, token=_token(ANN))
        assert second.answer() == 200
        assert first.ended_within(1.0), "the first stream did not end"
        mid = _send(srv, CAT, "@ann second", token=_token(CAT))
        assert second.got(mid, timeout=5)
        second.close()
        _wake(srv)
        first.close()


def test_30_streams_leave_one_entry_and_one_thread(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        before = set(threading.enumerate())
        streams = []

        def server_threads():
            """Threads the streams started in the server: not the client readers,
            not the event loop's workers, nothing left by an earlier test."""
            ours = {s._thread for s in streams}
            return [
                t for t in threading.enumerate()
                if t not in before and t not in ours
                and not t.name.startswith("asyncio_")
            ]

        for _ in range(30):
            streams.append(_open(srv, gen, token=_token(ANN)))
        # Let the replaced streams see the wake and end.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if len(server_threads()) <= 1:
                break
            time.sleep(0.05)
        # One entry in the dict for this agent (the last stream's own).
        assert ANN in srv.httpd.inbox_streams
        assert len(server_threads()) == 1, server_threads()
        for s in streams:
            s.close()
        _wake(srv)


def test_a_refused_call_never_changes_the_dict(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        # A 401 (no token) and a 409 (old generation) must not touch the dict.
        assert srv.get("/a2a/inbox/stream?generation=1")[0] == 401
        assert srv.get(f"/a2a/inbox/stream?generation={gen + 99}",
                       token=_token(ANN))[0] == 409
        assert ANN in srv.httpd.inbox_streams
        assert not stream.ended
        mid = _send(srv, CAT, "@ann still", token=_token(CAT))
        assert stream.got(mid, timeout=5)
        stream.close()


def test_token_withdrawn_while_open_ends_at_the_next_check(tmp_path, monkeypatch):
    _fast_check(monkeypatch)
    revoked = []
    with RevocableServer(tmp_path, revoked=revoked) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        revoked.append(ANN)  # withdraw the token
        assert stream.ended_within(5.0), "the stream did not end after withdrawal"
        # Mail sent after the stream ended is not in what the client got.
        mid = _send(srv, CAT, "@ann after", token=_token(CAT))
        time.sleep(0.3)
        assert mid not in stream.arrived
        stream.close()


def test_token_run_out_while_open_ends_at_the_next_check(tmp_path, monkeypatch):
    _fast_check(monkeypatch)
    with RevocableServer(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        # Valid at open, but it runs out while the stream is open: the next
        # identity check (0.2 s here) ends the stream.
        token = _token(ANN, exp=time.time() + 1.0)
        stream = _open(srv, gen, token=token)
        assert stream.answer() == 200
        assert stream.ended_within(5.0), "the stream did not end after the token ran out"
        stream.close()


def test_a_client_that_goes_away_leaves_its_entry(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        gone = _open(srv, gen, token=_token(ANN))
        assert gone.answer() == 200
        gone.close()
        # The entry is gone after the next keepalive (the clock check is 5 s).
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not srv.httpd.inbox_streams.get(ANN):
                break
            time.sleep(0.1)
        assert not srv.httpd.inbox_streams.get(ANN), "the dict entry is still there"
        # A new stream of the same agent works.
        mid = _send(srv, CAT, "@ann fresh", token=_token(CAT))
        fresh = _open(srv, gen, token=_token(ANN))
        assert fresh.answer() == 200
        assert fresh.got(mid, timeout=5)
        fresh.close()


def test_a_channel_the_agent_may_not_read_is_not_sent(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        # "closed" is readable by BEN only, so ANN cannot read it; "members"
        # is ANN-only by membership, so ANN CAN read it (a control: the gate
        # admits a member). ANN may read only the "open" one.
        cfg.set_acl("closed", read=[BEN], data_dir=srv.dir)
        assert srv.post("/a2a/threads", {"thread": "members", "participants": [ANN, CAT]},
                        token=_token(ANN))[0] == 200
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        # CAT sends to ANN in each channel: ANN has a row for each, but may
        # only read the one in "open".
        closed = _send(srv, CAT, "@ann closed", thread="closed", token=_token(CAT))
        members = _send(srv, CAT, "@ann members", thread="members", token=_token(CAT))
        open_mid = _send(srv, CAT, "@ann open", thread="open", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(open_mid, timeout=5)
        time.sleep(0.5)
        assert closed not in stream.arrived
        assert members in stream.arrived  # ANN is a member: the gate admits it
        blob = json.dumps(stream.frames)
        assert "closed" not in blob
        # Later mail in another channel still arrives.
        later = _send(srv, CAT, "@ann later", thread="open", token=_token(CAT))
        assert stream.got(later, timeout=5)
        stream.close()


def test_a_hidden_message_is_not_sent(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        hidden = _send(srv, CAT, "@ann hidden", token=_token(CAT))
        # Supersede (hide) the message before the stream reads it.
        assert _admin_post(srv, "/a2a/admin/supersede-message", {"id": hidden})[0] == 200
        visible = _send(srv, CAT, "@ann visible", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(visible, timeout=5)
        time.sleep(0.5)
        assert hidden not in stream.arrived
        stream.close()


def test_a_deleted_channel_is_not_sent(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        gone = _send(srv, CAT, "@ann gone", thread="dead", token=_token(CAT))
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "dead"})[0] == 200
        alive = _send(srv, CAT, "@ann alive", thread="t", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(alive, timeout=5)
        time.sleep(0.5)
        assert gone not in stream.arrived
        stream.close()


def test_an_unreadable_message_comes_when_the_right_is_given(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        # "closed" starts readable by no one; ANN has a row but cannot read it.
        cfg.set_acl("closed", read=[], data_dir=srv.dir)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann closed", thread="closed", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        time.sleep(0.5)
        assert mid not in stream.arrived
        # Give ANN the right and move the clock on: the message comes.
        cfg.set_acl("closed", read=[ANN], data_dir=srv.dir)
        _set_next_try(srv, ANN, mid, time.time() - 1)
        assert stream.got(mid, timeout=10)
        stream.close()


def test_anns_stream_never_has_bens_message(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        _names(srv)
        ann_gen = _claim(srv, _token(ANN), placement="ap")[1]["generation"]
        ben_mid = _send(srv, CAT, "@ben private", token=_token(CAT))
        ann = _open(srv, ann_gen, token=_token(ANN))
        assert ann.answer() == 200
        _send(srv, CAT, "@ann public", token=_token(CAT))
        ann.count(1, timeout=5)
        time.sleep(0.5)
        assert ben_mid not in ann.arrived
        assert all(f.get("body") != "@ben private" for f in ann.frames)
        ann.close()


def test_a2a_stream_gives_the_same_bytes(tmp_path, monkeypatch):
    # /a2a/stream is untouched: its frames keep the same shape. Open it, wait
    # for the 200 (so the stream is listening), then send one message.
    with Server(tmp_path) as srv:
        host, port = "127.0.0.1", srv.port
        sock = socket.create_connection((host, port), timeout=10)
        sock.sendall(b"GET /a2a/stream?thread=t HTTP/1.1\r\nHost: x\r\n\r\n")
        sock.settimeout(10)
        try:
            # Read the status line and headers until the blank line.
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = sock.recv(1)
                if not chunk:
                    break
                head += chunk
            assert b" 200 " in head[:20], head[:40]
            mid = _send(srv, CAT, "@ann plain", thread="t", token=_token(CAT))
            sock.settimeout(5)
            data = b""
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
                # The whole frame: one read can end in the middle of the JSON.
                if b"\n\n" in data[data.find(b"data: "):] and b"data: " in data:
                    break
            line = [l for l in data.split(b"\n") if l.startswith(b"data: ")][0]
            msg = json.loads(line[6:])
            assert msg["id"] == mid
            assert msg["body"] == "@ann plain"
            assert msg["thread"] == "t"
        finally:
            sock.close()


# ---------------------------------------------------------------------------
# Repair points: the a2a_receive grant, the id read, the error after the 200
# ---------------------------------------------------------------------------


def test_enforce_with_only_a2a_send_is_403(tmp_path, monkeypatch):
    # enforce on, an agent that only has a2a_send: the stream refuses before
    # any byte, the dict is untouched, and a running stream is not ended.
    _fast_check(monkeypatch)
    with GrantServer(
        tmp_path,
        grants=[
            {"canonical_id": ANN, "scope": "a2a_receive"},
            {"canonical_id": CAT, "scope": "a2a_send"},
        ],
        enforce=True,
    ) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        # A granted stream of the same agent is running.
        running = _open(srv, gen, token=_token(ANN))
        assert running.answer() == 200
        # ANN's a2a_receive grant is taken away, then a new (ungranted) call:
        # it is refused 403 before any byte, the dict keeps the running entry,
        # and the running stream is not ended by the refused call.
        srv.grants[:] = [g for g in srv.grants if g["canonical_id"] != ANN]
        assert srv.get(f"/a2a/inbox/stream?generation={gen}", token=_token(ANN)) == (
            403, {"error": "a2a read: no a2a_receive grant"}
        )
        assert srv.httpd.inbox_streams.get(ANN) is not None
        assert not running.ended, "the refused call ended the running stream"
        # The running stream itself ends at its next check (grant gone).
        assert running.ended_within(5.0), "the running stream did not end at the next check"
        running.close()


def test_warn_mode_with_no_grant_is_200(tmp_path, monkeypatch):
    # warn mode (the default) and no grant: the stream opens (200), the grant
    # is only logged.
    with GrantServer(tmp_path, grants=[], enforce=False) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        mid = _send(srv, CAT, "@ann warn", token=_token(CAT))
        assert stream.got(mid, timeout=5)
        stream.close()


def test_grants_unavailable_is_403(tmp_path, monkeypatch):
    # the grant cannot be checked (the feed is down): 403 in BOTH modes,
    # before any stream byte and before the dict.
    _fast_check(monkeypatch)
    with GrantServer(tmp_path, grants_down=True, enforce=False) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p")
        assert srv.get("/a2a/inbox/stream?generation=1", token=_token(ANN)) == (
            403, {"error": "a2a read: grants unavailable"}
        )
        assert ANN not in srv.httpd.inbox_streams


def test_grant_taken_away_while_open_ends_the_stream(tmp_path, monkeypatch):
    # the grant is taken away while the stream is open: the next check ends
    # it, and mail sent after that is not in what the client got. CAT keeps
    # its a2a_send grant so the send after the end succeeds.
    _fast_check(monkeypatch, 0.2)
    with GrantServer(
        tmp_path,
        grants=[
            {"canonical_id": ANN, "scope": "a2a_receive"},
            {"canonical_id": CAT, "scope": "a2a_send"},
        ],
        enforce=True,
    ) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        # ANN's grant goes away (CAT's stays); the next 0.2 s check ends it.
        srv.grants[:] = [g for g in srv.grants if g["canonical_id"] != ANN]
        assert stream.ended_within(5.0), "the stream did not end after the grant went"
        mid = _send(srv, CAT, "@ann after", token=_token(CAT))
        time.sleep(0.3)
        assert mid not in stream.arrived
        stream.close()


def test_envelopes_read_only_the_ids(tmp_path, monkeypatch):
    # an agent away a long time has one old and one new id; the envelope read
    # must pull only those two archive rows, not the whole span between them.
    with Server(tmp_path) as srv:
        _names(srv)
        _claim(srv, _token(ANN), placement="p", allow_many=True)
        ids = _bulk_rows(srv, ANN, 1002)
        keep = [ids[0], ids[-1]]  # two ids, 1000 messages apart
        from taosmd import archive as archive_mod

        counted: list[tuple[str, int]] = []
        real_query = archive_mod.ArchiveStore.query

        async def spy_query(self, *a, **k):
            rows = await real_query(self, *a, **k)
            counted.append(("query", len(rows)))
            return rows

        monkeypatch.setattr(archive_mod.ArchiveStore, "query", spy_query)
        if hasattr(archive_mod.ArchiveStore, "query_by_ids"):
            real_by_ids = archive_mod.ArchiveStore.query_by_ids

            async def spy_by_ids(self, id_list, *a, **k):
                rows = await real_by_ids(self, id_list, *a, **k)
                counted.append(("by_ids", len(rows)))
                return rows

            monkeypatch.setattr(archive_mod.ArchiveStore, "query_by_ids", spy_by_ids)
        result = srv.httpd.service_loop.run(
            service.a2a_link_envelopes(keep, data_dir=srv.dir)
        )
        assert sorted(result) == sorted(keep)
        total = sum(n for _, n in counted)
        assert total == 2, f"the envelope read pulled {total} archive rows, want 2"


def test_a_service_error_after_the_200_ends_the_stream(tmp_path, monkeypatch):
    # a failure that is not an OSError (here: the third due raises) must not
    # write a second answer into the open stream: log and end, no HTTP/1.1
    # after the first head.
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        calls = {"n": 0}
        real_due = service.a2a_link_due

        async def flaky_due(agent_id, generation, *, data_dir=None):
            calls["n"] += 1
            if calls["n"] >= 3:  # the third due (the loop's first) fails
                raise RuntimeError("locked store")
            return await real_due(agent_id, generation, data_dir=data_dir)

        monkeypatch.setattr(service, "a2a_link_due", flaky_due)
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.ended_within(5.0), "the stream did not end after the service error"
        after_head = stream.raw.split(b"\r\n\r\n", 1)[-1]
        assert b"HTTP/" not in after_head, "a second answer went into the stream"
        stream.close()


def test_rename_then_delete_message_arrives(tmp_path, monkeypatch):
    """Send to `old`, rename `old`->`new`, delete `old`, message arrives."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann rename", thread="old", token=_token(CAT))
        assert _admin_post(srv, "/a2a/admin/rename-channel", {"from": "old", "to": "new"})[0] == 200
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "old"})[0] == 200
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(mid, timeout=5), "message sent to old should arrive after rename+delete"
        stream.close()


def test_rename_both_names_deleted_message_missing(tmp_path, monkeypatch):
    """renamed and then BOTH names deleted: the message does not arrive."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann both-deleted", thread="old", token=_token(CAT))
        assert _admin_post(srv, "/a2a/admin/rename-channel", {"from": "old", "to": "new"})[0] == 200
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "old"})[0] == 200
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "new"})[0] == 200
        visible = _send(srv, CAT, "@ann visible", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(visible, timeout=5)
        time.sleep(0.5)
        assert mid not in stream.arrived, "message should not arrive when both names deleted"
        stream.close()


@pytest.mark.parametrize("deleted, arrives", [(("old", "mid"), True), (("new",), False)])
def test_renamed_twice_the_last_name_decides(tmp_path, monkeypatch, deleted, arrives):
    """old -> mid -> new: only deleting `new` keeps the message back, and it is put off, not offered again at once."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann twice", thread="old", token=_token(CAT))
        for frm, to in (("old", "mid"), ("mid", "new")):
            assert _admin_post(srv, "/a2a/admin/rename-channel", {"from": frm, "to": to})[0] == 200
        for name in deleted:
            assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": name})[0] == 200
        visible = _send(srv, CAT, "@ann visible", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(visible, timeout=5)
        time.sleep(0.5)
        assert (mid in stream.arrived) is arrives
        if not arrives:
            assert srv.httpd.service_loop.run(service.a2a_link_due(ANN, gen, data_dir=srv.dir)) == []
        stream.close()


def test_rename_delete_supersede_hidden_message_missing(tmp_path, monkeypatch):
    """renamed, old name deleted, and the message hidden with supersede-message: does not arrive."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann supersede", thread="old", token=_token(CAT))
        assert _admin_post(srv, "/a2a/admin/supersede-message", {"id": mid})[0] == 200
        assert _admin_post(srv, "/a2a/admin/rename-channel", {"from": "old", "to": "new"})[0] == 200
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "old"})[0] == 200
        visible = _send(srv, CAT, "@ann visible", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(visible, timeout=5)
        time.sleep(0.5)
        assert mid not in stream.arrived, "superseded message should not arrive after rename+delete"
        stream.close()


def test_rename_delete_acl_no_right_message_missing(tmp_path, monkeypatch):
    """renamed, old name deleted, and the reader has no right to read `new`: does not arrive."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        cfg.set_acl("new", read=[], data_dir=srv.dir)
        mid = _send(srv, CAT, "@ann acl-test", thread="old", token=_token(CAT))
        assert _admin_post(srv, "/a2a/admin/rename-channel", {"from": "old", "to": "new"})[0] == 200
        assert _admin_post(srv, "/a2a/admin/delete-channel", {"channel": "old"})[0] == 200
        visible = _send(srv, CAT, "@ann visible", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(visible, timeout=5)
        time.sleep(0.5)
        assert mid not in stream.arrived, "message should not arrive when reader lacks right to new"
        stream.close()


# ---------------------------------------------------------------------------
# tsk-3lam6x inbox stream repairs (red-first for 1, 5, 6)
# ---------------------------------------------------------------------------


def test_client_leaves_before_headers_leaves_no_entry(tmp_path, monkeypatch):
    """(1) A client that leaves before the headers leaves no entry behind."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        real = service.a2a_write_signal
        calls = {"n": 0}

        async def flaky_write_signal(*, data_dir=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom before headers")
            return await real(data_dir=data_dir)

        monkeypatch.setattr(service, "a2a_write_signal", flaky_write_signal)
        try:
            srv.get(f"/a2a/inbox/stream?generation={gen}", token=_token(ANN))
        except Exception:
            pass
        with srv.httpd.inbox_streams_lock:
            assert ANN not in srv.httpd.inbox_streams


def test_head_hands_out_nothing_message_arrives_on_next_get(tmp_path):
    """(5) HEAD hands out nothing: the message still arrives on the next GET, attempt 1."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        mid = _send(srv, CAT, "@ann hello", token=_token(CAT))
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
        req = (
            f"HEAD /a2a/inbox/stream?generation={gen} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"Authorization: Bearer {_token(ANN)}\r\n\r\n"
        )
        s.sendall(req.encode())
        try:
            s.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = s.recv(4096)
            if not chunk:
                break
            resp += chunk
        s.close()
        assert b" 200 " in resp.split(b"\r\n", 1)[0]
        assert b"content-type: text/event-stream" in resp.lower()
        # give a wrongly-started stream a moment to hand over / settle
        time.sleep(0.3)
        _wake(srv)
        time.sleep(0.2)
        with srv.httpd.inbox_streams_lock:
            assert ANN not in srv.httpd.inbox_streams
        rows = _rows(srv, ANN)
        handed = [(m, st, att) for (m, st, att, _pr) in rows if m == mid]
        assert handed == [(mid, 0, 0)]  # still waiting, attempt 0
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(mid, timeout=5)
        assert stream.frames[0]["attempt"] == 1
        stream.close()


def test_readable_message_behind_unreadable_ones_arrives_quickly(tmp_path):
    """(6) One readable message behind 450 unreadable ones arrives within 3 seconds."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        cfg.set_acl("secret", read=["other"], data_dir=srv.dir)
        db = sqlite3.connect(f"{srv.dir}/archive-index.db")
        with db:
            for i in range(450):
                cur = db.execute(
                    "INSERT INTO archive_index (timestamp, event_type, agent_name, app_id,"
                    " summary, file_path, line_number, data_json) VALUES (?, 'a2a', 'cat',"
                    " 'secret', '', 'x', 0, ?)",
                    (1.0 + i, json.dumps({"from": CAT, "body": f"@ann secret {i}",
                                          "thread": "secret"})),
                )
                mid = cur.lastrowid
                db.execute(
                    "INSERT OR IGNORE INTO a2a_delivery (agent_id, message_id, reason, created_at)"
                    " VALUES (?, ?, 'mention', 1.0)",
                    (ANN, mid),
                )
        db.close()
        good = _send(srv, CAT, "@ann readable", token=_token(CAT))
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        assert stream.got(good, timeout=3.0), (
            "readable message behind 450 unreadable ones did not arrive within 3s"
        )
        stream.close()


def test_old_generation_after_first_check_gets_409_and_newer_stream_stays_open(tmp_path):
    """(2) An old generation that passes the first check and then waits gets 409, and the newer stream stays open."""
    with Server(tmp_path) as srv:
        _names(srv)
        old = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        calls = {"n": 0}
        real_due = service.a2a_link_due

        async def gated_due(agent_id, generation, *, data_dir=None):
            calls["n"] += 1
            if agent_id == ANN and generation == old and calls["n"] == 2:
                # Simulate the window between first check and storing the entry:
                # a newer claim takes over before the recheck runs.
                await service.a2a_link_claim(
                    ANN, "p2", takeover=True, data_dir=srv.dir
                )
            return await real_due(agent_id, generation, data_dir=data_dir)

        orig_run = srv.httpd.service_loop.run

        def run_wrap(coro):
            name = getattr(getattr(coro, "cr_code", None), "co_name", "")
            if name == "a2a_link_due":
                cr = coro.cr_frame
                args = cr.f_locals
                coro.close()
                return orig_run(
                    gated_due(
                        args["agent_id"], args["generation"], data_dir=args.get("data_dir")
                    )
                )
            return orig_run(coro)

        srv.httpd.service_loop.run = run_wrap

        status, body = srv.get(
            f"/a2a/inbox/stream?generation={old}", token=_token(ANN)
        )
        assert status == 409
        assert body["error"] == "old_generation"

        # The newer stream (claimed during the window) stays open.
        new_gen = _claim(srv, _token(ANN), placement="p3", takeover=True)[1]["generation"]
        stream = _open(srv, new_gen, token=_token(ANN))
        assert stream.answer() == 200
        good = _send(srv, CAT, "@ann hi", token=_token(CAT))
        assert stream.got(good, timeout=5)
        stream.close()


def test_write_timeout_on_connection_ends_stream(tmp_path, monkeypatch):
    """(4) With the timeout set to 1 second, a client that never reads is gone from inbox_streams within 5 seconds."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        monkeypatch.setattr(http_server, "_STREAM_WRITE_TIMEOUT_SECONDS", 0.2, raising=False)
        monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 0.05, raising=False)

        from http.server import BaseHTTPRequestHandler
        orig_setup = BaseHTTPRequestHandler.setup

        def tiny_sndbuf_setup(self):
            orig_setup(self)
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
            except OSError:
                pass

        monkeypatch.setattr(BaseHTTPRequestHandler, "setup", tiny_sndbuf_setup)

        s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        req = (
            f"GET /a2a/inbox/stream?generation={gen} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"Authorization: Bearer {_token(ANN)}\r\n"
            f"Accept: text/event-stream\r\n\r\n"
        )
        s.sendall(req.encode())
        # Read only headers; stop reading body so server writes block.
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        assert b"200" in buf.split(b"\r\n", 1)[0]
        # Produce enough data to fill kernel buffers and force a blocking send.
        deadline = time.monotonic() + 5.0
        gone = False
        while time.monotonic() < deadline:
            with srv.httpd.inbox_streams_lock:
                if ANN not in srv.httpd.inbox_streams:
                    gone = True
                    break
            for _ in range(20):
                _send(srv, CAT, "@ann " + ("z" * 12000), token=_token(CAT))
            _wake(srv)
            time.sleep(0.05)
        s.close()
        assert gone, "stream entry remained after client stopped reading"


def test_nothing_to_hand_out_due_calls_stay_below_limit(tmp_path, monkeypatch):
    """(6) With nothing to hand out, the number of a2a_link_due calls in 1 second stays below 5."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        calls = {"n": 0}
        real_due = service.a2a_link_due

        async def counted_due(agent_id, generation, *, data_dir=None):
            calls["n"] += 1
            return await real_due(agent_id, generation, data_dir=data_dir)

        orig_run = srv.httpd.service_loop.run

        def run_wrap(coro):
            name = getattr(getattr(coro, "cr_code", None), "co_name", "")
            if name == "a2a_link_due":
                cr = coro.cr_frame
                args = cr.f_locals
                coro.close()
                return orig_run(
                    counted_due(
                        args["agent_id"], args["generation"], data_dir=args.get("data_dir")
                    )
                )
            return orig_run(coro)

        srv.httpd.service_loop.run = run_wrap
        stream = _open(srv, gen, token=_token(ANN))
        assert stream.answer() == 200
        # Let the stream run with nothing to hand out.
        calls["n"] = 0
        time.sleep(1.0)
        n = calls["n"]
        stream.close()
        assert n < 5, f"a2a_link_due called {n} times in 1s with nothing to hand out"


@pytest.mark.parametrize("fault", [RuntimeError("locked store"), sqlite3.OperationalError("locked")])
def test_a_fault_in_the_second_check_is_a_500_and_leaves_the_open_stream(tmp_path, monkeypatch, fault):
    """(1, 2) Nothing is out yet, so the client gets an answer, and the stream that is open stays."""
    with Server(tmp_path) as srv:
        _names(srv)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        stream.idle()
        before = srv.httpd.inbox_streams[ANN]
        real_due = service.a2a_link_due
        real_signal = service.a2a_write_signal
        armed = {"on": False}

        async def signal_then_arm(*, data_dir=None):
            # Asked for once per request, between the first and the second check.
            armed["on"] = True
            return await real_signal(data_dir=data_dir)

        async def flaky_due(agent_id, generation, *, data_dir=None):
            if armed["on"]:
                armed["on"] = False
                raise fault
            return await real_due(agent_id, generation, data_dir=data_dir)

        monkeypatch.setattr(service, "a2a_write_signal", signal_then_arm)
        monkeypatch.setattr(service, "a2a_link_due", flaky_due)
        second = _open(srv, gen, token=_token(ANN))
        assert second.answer(timeout=5.0) == 500
        second.close()
        assert srv.httpd.inbox_streams.get(ANN) is before
        armed["on"] = False
        good = _send(srv, CAT, "@ann still here", token=_token(CAT))
        assert stream.got(good, timeout=5)
        stream.close()


def test_unreadable_mail_does_not_move_the_keepalive(tmp_path, monkeypatch):
    """(6) Keepalives go by the clock only, also while unreadable mail comes in."""
    monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 1.0)
    with Server(tmp_path) as srv:
        _names(srv)
        cfg.set_acl("closed", read=[BEN], data_dir=srv.dir)
        gen = _claim(srv, _token(ANN), placement="p")[1]["generation"]
        stream = _open(srv, gen, token=_token(ANN))
        stream.idle()
        start = stream._keepalives
        end = time.monotonic() + 4.0
        while time.monotonic() < end:  # one every 0.3 s, well inside the keepalive time
            _send(srv, CAT, "@ann closed", thread="closed", token=_token(CAT))
            time.sleep(0.3)
        assert stream._keepalives - start >= 3
        assert not stream.frames
        stream.close()
