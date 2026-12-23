"""GET /a2a/stream: a write wakes it, it resumes by message id, nothing is capped."""

from __future__ import annotations

import json
import socket
import sqlite3
import statistics
import threading
import time
import types

import pytest

from taosmd import api as taosmd_api
from taosmd import archive as archive_mod
from taosmd import http_server, service
from tests.test_a2a_channel_acl_messages_stream import (
    ADMIN,
    ALICE,
    CHAN,
    _build,
    _call,
    _restrict,
    _token,
)


class Stream:
    """An open /a2a/stream, read in a thread until it is closed."""

    def __init__(self, srv, token=None, last_event_id=None, **params):
        self.frames: list[dict] = []
        self.id_lines: list[int] = []
        self.arrived: dict[str, float] = {}
        self.status = 0
        self._news = threading.Condition()
        self._keepalives = 0
        host, port = srv.base.split("//")[1].split(":")
        query = "&".join(f"{k}={v}" for k, v in params.items())
        head = f"GET /a2a/stream?{query} HTTP/1.1\r\nHost: {host}:{port}\r\n"
        if token:
            head += f"Authorization: Bearer {token}\r\n"
        if last_event_id is not None:
            head += f"Last-Event-ID: {last_event_id}\r\n"
        self._sock = socket.create_connection((host, int(port)), timeout=20)
        self._sock.sendall((head + "\r\n").encode())
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        try:
            with self._sock.makefile("rb") as lines:
                status = int(lines.readline().split()[1])
                for line in lines:
                    if line == b"\r\n":
                        break
                with self._news:
                    self.status = status
                    self._news.notify_all()
                for line in lines:
                    with self._news:
                        if line.startswith(b"id: "):
                            self.id_lines.append(int(line[4:]))
                        elif line.startswith(b"data: "):
                            msg = json.loads(line[6:])
                            self.frames.append(msg)
                            self.arrived[msg["body"]] = time.monotonic()
                        elif line.startswith(b": keepalive"):
                            self._keepalives += 1
                        self._news.notify_all()
        except (OSError, ValueError):
            pass  # closed by the test

    def _until(self, done, timeout):
        with self._news:
            return self._news.wait_for(done, timeout)

    def idle(self, timeout=10.0):
        """Wait for a keepalive: a pass had nothing to send, from here on it waits."""
        assert self._until(lambda: self._keepalives, timeout), self.status
        return self

    def answer(self, timeout=10.0):
        """The HTTP status, as soon as it is there. For messages use got() or count()."""
        self._until(lambda: self.status, timeout)
        return self.status

    def got(self, body, timeout=5.0):
        return self._until(lambda: body in self.arrived, timeout)

    def count(self, n, timeout=30.0):
        """Wait for ``n`` frames, return how many there are."""
        self._until(lambda: len(self.frames) >= n, timeout)
        return len(self.frames)

    @property
    def bodies(self):
        return [f["body"] for f in self.frames]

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


@pytest.fixture
def bus(tmp_path, monkeypatch):
    """A server whose streams wait 30 s when nothing wakes them."""
    monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 30.0, raising=False)
    srv, httpd, thread = _build(tmp_path, monkeypatch, enforce=False)
    streams = []

    def open_stream(**kwargs):
        streams.append(Stream(srv, **kwargs))
        return streams[-1]

    srv.stream = open_stream
    before = set(threading.enumerate())
    try:
        yield srv
    finally:
        for stream in streams:
            stream.close()
        # A waiting stream sees that its client is gone at its next write. Wake
        # them all, so that none is left to run into the next test. A wake with
        # nothing to send writes only when a keepalive is due: with 0 s, always.
        monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 0.0, raising=False)
        archive = httpd.service_loop.run(
            taosmd_api._ensure_stores(str(srv.data_dir))
        )["archive"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(
            t.is_alive() and "process_request" in t.name
            for t in set(threading.enumerate()) - before
        ):
            if hasattr(archive, "a2a_written"):
                archive.a2a_written.bump()
            time.sleep(0.02)
        left = [
            t for t in set(threading.enumerate()) - before
            if t.is_alive() and "process_request" in t.name
        ]
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        httpd.service_loop.close()
    assert not left, "a stream did not end after its client left"


def _module_time(**changes):
    """The ``time`` module with some functions replaced, for one module only."""
    stand_in = types.SimpleNamespace(
        **{k: getattr(time, k) for k in dir(time) if not k.startswith("_")}
    )
    vars(stand_in).update(changes)
    return stand_in


def _send_many(srv, n, thread="general"):
    """Write ``n`` messages, return their ids."""

    async def write():
        return [
            (await service.a2a_send(
                "agentA", f"{thread}-{i}", thread=thread, data_dir=str(srv.data_dir)
            ))["id"]
            for i in range(n)
        ]

    return srv.httpd.service_loop.run(write())


def _ids_until_now(srv, stream, thread="general"):
    """The ids of everything the stream sent before a message written now."""
    srv.send("agentA", thread, body="end")
    assert stream.got("end", timeout=30), (stream.status, len(stream.frames))
    assert stream.bodies[-1] == "end"
    return stream.ids[:-1]


# a. A write wakes the stream.

@pytest.mark.parametrize("how", ["send", "import", "thread"])
def test_a_write_wakes_the_stream(bus, monkeypatch, how):
    # The fixed sleep of the old loop, made long enough to be seen.
    monkeypatch.setattr(http_server, "time", _module_time(sleep=lambda s: time.sleep(30)))
    channel = "general"
    if how == "thread":
        channel = "made-thread"
        status, raw = _call(
            "POST", f"{bus.base}/a2a/threads",
            {"thread": channel, "participants": [ALICE]}, _token(ALICE),
        )
        assert status == 200, raw
    stream = bus.stream(thread=channel, token=_token(ALICE)).idle()
    write = bus.imp if how == "import" else bus.send
    status, raw = write(ALICE, channel, body="wake up", token=_token(ALICE))
    assert status == 200, raw
    assert stream.got("wake up"), "the message did not arrive within 5 seconds"


# b. No cap.

def test_all_waiting_messages_arrive_with_since(bus):
    since = time.time() - 60
    ids = _send_many(bus, 990)
    got = _ids_until_now(bus, bus.stream(thread="general", since=since))
    assert len(got) == 990
    assert got == ids


def test_all_waiting_messages_arrive_with_after_id(bus):
    first, *rest = _send_many(bus, 990)
    assert _ids_until_now(bus, bus.stream(thread="general", after_id=first)) == rest


# c. The same timestamp twice.

def test_second_message_with_the_same_timestamp_arrives(bus, monkeypatch):
    now = time.time()
    monkeypatch.setattr(archive_mod, "time", _module_time(time=lambda: now))
    stream = bus.stream(thread="general", since=now - 60)
    bus.send("agentA", "general", body="first")
    assert stream.got("first")
    bus.send("agentA", "general", body="second")
    assert stream.got("second")
    assert len({f["ts"] for f in stream.frames}) == 1


def test_since_in_the_future_holds_messages_back(bus, monkeypatch):
    since = time.time() + 3600
    stream = bus.stream(thread="general", since=since).idle()
    bus.send("agentA", "general", body="too early")
    monkeypatch.setattr(archive_mod, "time", _module_time(time=lambda: since + 1))
    bus.send("agentA", "general", body="later")
    assert stream.got("later")
    assert stream.bodies == ["later"]


# d. Cut in the middle of a page.

def test_resume_in_the_middle_of_a_page(bus):
    ids = _send_many(bus, 300)
    first = bus.stream(thread="general", after_id=0)
    assert first.count(137) >= 137
    first.close()
    read = first.ids[:137]
    second = bus.stream(thread="general", last_event_id=read[-1])
    assert read + _ids_until_now(bus, second) == ids


# e. Rights change while the stream is open.

def test_rights_are_read_again_for_every_page(bus):
    _restrict(bus)
    stream = bus.stream(token=_token(ALICE)).idle()
    bus.send(ALICE, CHAN, body="allowed", token=_token(ALICE))
    assert stream.got("allowed")
    _restrict(bus, read=("bob",))
    bus.send(ALICE, CHAN, body="denied", token=_token(ALICE))
    bus.send("agentA", "general", body="open")
    assert stream.got("open")
    _restrict(bus)
    bus.send(ALICE, CHAN, body="allowed again", token=_token(ALICE))
    assert stream.got("allowed again")
    assert stream.bodies == ["allowed", "open", "allowed again"]


# f. What an id may look like, and which one counts.

@pytest.mark.parametrize("how", ["after_id", "Last-Event-ID"])
@pytest.mark.parametrize("bad", [
    "abc", "-1", "1.5", "%2B3", "above",
    pytest.param("9" * 100, id="100-digits"),
    pytest.param("9" * 5000, id="5000-digits"),
])
def test_bad_id_is_a_400(bus, bad, how):
    newest = _send_many(bus, 3)[-1]
    if bad == "above":
        bad = str(newest + 1000)
    if how == "after_id":
        stream = bus.stream(after_id=bad)
    else:
        stream = bus.stream(last_event_id=bad.replace("%2B", "+"))
    assert stream.answer() == 400


def test_newest_id_is_accepted(bus):
    newest = _send_many(bus, 3)[-1]
    assert bus.stream(after_id=newest).idle().status == 200


@pytest.mark.parametrize("bad", [{"after_id": "abc"}, {"since": "1444"}])
def test_bad_query_is_a_400_beside_a_good_header(bus, bad):
    stream = bus.stream(last_event_id=0, **bad)
    assert stream.answer() == 400


def test_order_of_header_after_id_and_since(bus):
    since = time.time() - 60
    ids = _send_many(bus, 3)
    header = bus.stream(last_event_id=ids[1], after_id=0, since=since)
    query = bus.stream(last_event_id="  ", after_id=ids[0], since=since)
    timestamp = bus.stream(last_event_id="", since=since)
    now = bus.stream(last_event_id="").idle()
    assert header.count(1) and query.count(2) and timestamp.count(3)
    assert _ids_until_now(bus, now) == []
    for stream, expected in ((header, ids[2:]), (query, ids[1:]), (timestamp, ids)):
        assert stream.got("end")
        assert stream.ids[:-1] == expected


# g. No busy loop.

def test_only_bus_messages_wake_the_stream(bus, monkeypatch):
    message_id = _send_many(bus, 1)[0]
    reads = []
    real_page = service.a2a_feed_page

    async def counted(**kwargs):
        reads.append(kwargs["after_id"])
        return await real_page(**kwargs)

    monkeypatch.setattr(service, "a2a_feed_page", counted)
    stream = bus.stream().idle()
    time.sleep(1.0)
    assert len(reads) == 1, "an idle stream reads again"
    run, data_dir = bus.httpd.service_loop.run, str(bus.data_dir)
    run(taosmd_api.ingest("Alice likes tea.", agent="maya", data_dir=data_dir))
    run(service.a2a_record_delivered(message_id, "bob", ts=time.time(), data_dir=data_dir))
    time.sleep(0.5)
    assert len(reads) == 1, "a memory or a receipt woke the stream"
    bus.send("agentA", "general", body="now")
    assert stream.got("now")


def test_a_failed_delivered_mark_does_not_end_the_stream(bus, monkeypatch, caplog):
    async def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(service, "a2a_record_delivered", broken)
    stream = bus.stream(thread="general", token=_token(ALICE)).idle()
    bus.send("agentA", "general", body="first")
    assert stream.got("first")
    bus.send("agentA", "general", body="second")
    assert stream.got("second"), "the stream ended after a failed delivered mark"
    assert stream.bodies == ["first", "second"]
    assert f"no delivered mark for message {stream.ids[0]}" in caplog.text


def test_keepalive_does_not_tell_of_messages_the_client_may_not_read(bus):
    _restrict(bus, read=("bob",))
    stream = bus.stream(token=_token(ALICE)).idle()
    for i in range(3):
        bus.send(ALICE, CHAN, body=f"secret {i}", token=_token(ALICE))
        time.sleep(0.2)
    bus.send("agentA", "general", body="open")
    assert stream.got("open")
    assert stream.bodies == ["open"]
    assert stream._keepalives == 1, "a message in a closed channel caused a keepalive"


def test_keepalives_come_by_the_clock(bus, monkeypatch):
    monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 0.2)
    stream = bus.stream(thread="general")
    assert stream._until(lambda: stream._keepalives >= 4, 5)


def test_message_of_another_process_is_found(bus, monkeypatch):
    monkeypatch.setattr(http_server, "_STREAM_CHECK_SECONDS", 0.2)
    stream = bus.stream(thread="general").idle()
    archive = bus.httpd.service_loop.run(
        taosmd_api._ensure_stores(str(bus.data_dir))
    )["archive"]
    # Another process has a signal of its own, this one never hears of it.
    monkeypatch.setattr(archive.a2a_written, "bump", lambda: None)
    bus.send("agentA", "general", body="from outside")
    assert stream.got("from outside")


# h. A renamed channel.

def test_renamed_channel_has_both_names_and_loses_nothing(bus):
    old = _send_many(bus, 2, "old")
    # More than one page without a message of the channel, in the middle.
    _send_many(bus, 450, "busy")
    old += _send_many(bus, 1, "old")
    status, raw = _call(
        "POST", f"{bus.base}/a2a/admin/rename-channel", {"from": "old", "to": "new"}, ADMIN
    )
    assert status == 200, raw
    new = _send_many(bus, 1, "new")
    stream = bus.stream(thread="new", after_id=0)
    assert stream.got("new-0")
    assert stream.ids == old + new


# With a remote server there are no ids to resume from.

def test_forwarding_server_polls_and_has_no_ids(bus, monkeypatch):
    asked = []

    class Remote:
        async def a2a_feed(self, *, thread, since, limit):
            asked.append(since)
            return [{"id": 7, "ts": since + 1, "from": "a", "body": f"remote-{len(asked)}",
                     "thread": "general"}]

    since = float(int(time.time()) - 60)
    with monkeypatch.context() as patch:
        patch.setattr(http_server, "time", _module_time(sleep=lambda s: time.sleep(0.05)))
        patch.setattr(service, "_get_remote", lambda data_dir=None: Remote())
        stream = bus.stream(since=since, last_event_id="not an id")
        assert stream.got("remote-3")
        assert stream.id_lines == []
        assert asked[:3] == [since, since + 1, since + 2]
        assert bus.stream(after_id=0).answer() == 400
        stream.close()


# i. The id line.

def test_every_frame_has_its_id_line(bus):
    ids = _send_many(bus, 5)
    stream = bus.stream(after_id=0)
    assert _ids_until_now(bus, stream) == ids
    assert stream.id_lines == stream.ids


# j. Speed. Printed, not asserted: run with -s.

def test_time_from_send_to_arrival(bus):
    stream = bus.stream(thread="general").idle()
    took = []
    for i in range(60):
        start = time.monotonic()
        bus.send("agentA", "general", body=f"speed-{i}")
        assert stream.got(f"speed-{i}")
        took.append((stream.arrived[f"speed-{i}"] - start) * 1000)
    took.sort()
    print(
        f"\nsend to arrival, 60 messages: p50 {statistics.median(took):.1f} ms, "
        f"p95 {took[56]:.1f} ms, max {took[-1]:.1f} ms"
    )


# The feed that shares its code with the stream.

def test_feed_counts_rows_before_the_drop_filters(bus):
    _send_many(bus, 3)
    status, raw = _call(
        "POST", f"{bus.base}/a2a/admin/delete-channel", {"channel": "general"}, ADMIN
    )
    assert status == 200, raw
    counted = []
    feed = service.a2a_feed(data_dir=str(bus.data_dir), raw_count=counted)
    assert bus.httpd.service_loop.run(feed) == []
    assert counted[0] >= 3
