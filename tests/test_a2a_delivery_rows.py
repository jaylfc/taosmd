"""Part 1b-1 of realtime A2A: the signed name list and one delivery row per agent."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import socket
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

from taosmd import a2a_delivery as d
from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, registry_auth, service

BUS = "bus-1"
KEY = Ed25519PrivateKey.generate()
OTHER_KEY = Ed25519PrivateKey.generate()
PUB_PEM = KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
ANN, BEN, CAT, DAN = "ann-2026", "ben-2026", "cat-2026", "dan-2026"
AGENTS = {ANN: ["ann", "ann-lead"], BEN: ["ben"], CAT: ["cat"], DAN: []}


def _b64(raw) -> str:
    return base64.urlsafe_b64encode(raw if isinstance(raw, bytes) else json.dumps(raw).encode()).rstrip(b"=").decode()


def _payload(agents=None, revision=10, **over) -> dict:
    agents = AGENTS if agents is None else agents
    out = {"typ": "taos-a2a-names", "iss": "taos-registry", "aud": BUS, "revision": revision, "iat": 1,
           "agents": [{"agent_id": a, "names": n} for a, n in agents.items()]}
    out.update(over)
    return out


def _signature(payload: str, key=KEY, header=None, **beside) -> dict:
    protected = _b64({"alg": "EdDSA"} if header is None else header)
    return {**beside, "protected": protected, "signature": _b64(key.sign(f"{protected}.{payload}".encode()))}


def _posted(payload, *signatures, **kw) -> dict:
    text = payload if isinstance(payload, str) else _b64(payload)
    return {"v": 1, "payload": text, "signatures": list(signatures) or [_signature(text, **kw)]}


def _read(body: dict) -> d.NameList:
    return d.read_name_list(json.dumps(body).encode(), public_key=lambda: PUB_PEM, bus_id=BUS)


def _token(sub, **extra):
    pem = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    return pyjwt.encode({"sub": sub, "iss": "taos-registry", **extra}, pem, algorithm="EdDSA")


# ---------------------------------------------------------------------------
# service level
# ---------------------------------------------------------------------------

class Bus:
    def __init__(self, path):
        self.dir = str(path)

    async def names(self, agents=None, revision=10):
        return await service.a2a_accept_names(_read(_posted(_payload(agents, revision))), data_dir=self.dir)

    async def send(self, sender, body, thread="general", **kw):
        return await service.a2a_send(sender, body, thread=thread, data_dir=self.dir, **kw)

    async def conn(self):
        return (await taosmd_api._ensure_stores(self.dir))["archive"]._conn

    async def rows(self, message_id=None):
        sql, args = "SELECT agent_id, message_id, state, reason FROM a2a_delivery", []
        if message_id is not None:
            sql, args = sql + " WHERE message_id = ?", [message_id]
        return [tuple(r) for r in (await self.conn()).execute(sql + " ORDER BY message_id, agent_id", args)]

    async def to(self, message_id):
        return {r[0]: r[3] for r in await self.rows(message_id)}

    async def reopen(self):
        await taosmd_api.close_stores(self.dir)

    async def old_version_writes(self, sender, body, thread="general", **data):
        """The index row a taOSmd without delivery rows leaves behind."""
        await self.reopen()
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        with db:
            cur = db.execute(
                """INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path,
                   line_number, data_json) VALUES (?, 'a2a', ?, ?, '', 'x', 0, ?)""",
                (time.time(), sender, thread, json.dumps({"from": sender, "body": body, "thread": thread, **data})))
        db.close()
        return cur.lastrowid


def bus_test(fn):
    """Run ``async def test(bus)`` on a fresh data dir and close its stores."""
    def test(tmp_path):
        async def main():
            bus = Bus(tmp_path / "data")
            try:
                await fn(bus)
            finally:
                await bus.reopen()
        asyncio.run(main())
    test.__name__, test.__doc__ = fn.__name__, fn.__doc__
    return test


@bus_test
async def test_without_a_list_nothing_changes(bus):
    sent = await bus.send("ann", "@ben hello @nobody")
    assert set(sent) == {"id", "from", "thread", "reply_to", "kind", "intent"}
    assert await bus.rows() == []
    conn = await bus.conn()
    for table in ("a2a_name", "a2a_unresolved", "a2a_thread_people"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert conn.execute("SELECT 1 FROM archive_settings WHERE key LIKE 'a2a_%'").fetchone() is None


@bus_test
async def test_short_name_in_the_address_line(bus):
    await bus.names()
    sent = await bus.send("cat", "\n  \n@Ben, @ann-lead: look\n@dan-2026 only in the second line")
    assert sent["delivery"] == {"to": [BEN, ANN], "unresolved": []}
    assert await bus.to(sent["id"]) == {BEN: "address", ANN: "address"}
    assert all(r[2] == d.WAITING for r in await bus.rows())


@bus_test
async def test_address_line_ends_after_300_characters(bus):
    await bus.names()
    sent = await bus.send("cat", "x" * 298 + " @ben" + " @ann")
    assert sent["delivery"]["to"] == [BEN]


@bus_test
async def test_recipient_is_the_first_rule(bus):
    await bus.names()
    sent = await bus.send("cat", "@ben and @ann", recipient="@BEN")
    assert await bus.to(sent["id"]) == {BEN: "recipient", ANN: "address"}


@bus_test
async def test_reply_goes_to_the_author_in_the_same_thread_only(bus):
    await bus.names()
    first = await bus.send("ann", "question")
    assert await bus.to((await bus.send("ben", "answer", reply_to=str(first["id"])))["id"]) == {ANN: "reply"}
    # From another thread the answer would tell who wrote a message the sender may not read.
    other = await bus.send("ben", "probe", thread="busy", reply_to=str(first["id"]))
    assert other["delivery"]["to"] == []
    for bad in ("abc", "9" * 40, "-1", "1.0", ""):
        assert (await bus.send("ben", "x", reply_to=bad))["delivery"]["to"] == []


@bus_test
async def test_one_to_one_thread(bus):
    await bus.names()
    assert (await bus.send("ann", "first", thread="pair"))["delivery"]["to"] == []
    sent = await bus.send("ben", "second", thread="pair")
    assert await bus.to(sent["id"]) == {ANN: "one_to_one"}
    await bus.send("cat", "third person", thread="pair")
    assert (await bus.send("ben", "now three", thread="pair"))["delivery"]["to"] == []


@bus_test
async def test_broadcast_threads_are_never_one_to_one(bus):
    cfg_path = f"{bus.dir}/config.json"
    await bus.names()
    await bus.send("ann", "a")
    assert (await bus.send("ben", "b"))["delivery"]["to"] == []
    with open(cfg_path, "w") as f:
        json.dump({"a2a_broadcast_threads": ["build"]}, f)
    await bus.send("ann", "a", thread="build")
    assert (await bus.send("ben", "b", thread="build"))["delivery"]["to"] == []
    # A renamed broadcast channel stays one.
    await service.admin_a2a_rename_channel("build", "dev", data_dir=bus.dir)
    assert (await bus.send("ben", "c", thread="dev"))["delivery"]["to"] == []


@bus_test
async def test_excluded_kinds(bus):
    await bus.names()
    first = await bus.send("ann", "start", thread="pair")
    for kind in ("ack", "receipt", "digest"):
        sent = await bus.send("ben", "@ann @new-one", thread="pair", kind=kind, reply_to=str(first["id"]))
        assert sent["delivery"] == {"to": [], "unresolved": []}, kind
    # A review counts by name, not by reply or thread.
    review = await bus.send("ben", "done", thread="pair", kind="review", reply_to=str(first["id"]))
    assert review["delivery"]["to"] == []
    assert (await bus.send("ben", "@ann done", thread="pair", kind="review"))["delivery"]["to"] == [ANN]


@bus_test
async def test_other_bus_events_are_no_mail(bus):
    await bus.names()
    await service.a2a_import([{"from": "ann", "body": "@ben old", "thread": "old"}], data_dir=bus.dir)
    await service.admin_a2a_rename_channel("cat", "ben", data_dir=bus.dir)
    assert await bus.rows() == []
    conn = await bus.conn()
    people = {tuple(r) for r in conn.execute("SELECT thread, agent_id FROM a2a_thread_people")}
    assert people == {("old", ANN)}
    assert not d.has_gap(conn)
    # The rename event carries a "from" field: that is a channel, not an author.
    await bus.send("ann", "next")
    assert await bus.rows() == []


@bus_test
async def test_three_spellings_of_a_sender_are_one(bus):
    await bus.names()
    for spelling in ("ann", "@Ann", ANN):
        assert (await bus.send(spelling, "@ann @ann-lead note", thread="pair"))["delivery"]["to"] == []
    assert (await bus.send("ben", "hi", thread="pair"))["delivery"]["to"] == [ANN]


@bus_test
async def test_unknown_spelling_counts_as_a_person(bus):
    await bus.names()
    await bus.send("ann", "a", thread="t")
    await bus.send("stranger", "b", thread="t")
    assert (await bus.send("ben", "c", thread="t"))["delivery"]["to"] == []


@bus_test
async def test_old_busy_thread_is_not_one_to_one(bus):
    for sender in ("ann", "ben", "cat", "stranger", DAN):
        await bus.send(sender, "old", thread="old-name")
    await service.admin_a2a_rename_channel("old-name", "busy", data_dir=bus.dir)
    await bus.send("ann", "old", thread="pair")
    await bus.names()
    assert await bus.rows() == []
    assert (await bus.send("ben", "hi", thread="busy"))["delivery"]["to"] == []
    assert (await bus.send("ben", "hi", thread="pair"))["delivery"]["to"] == [ANN]


@bus_test
async def test_unknown_name_is_reported_and_found_by_a_newer_list(bus):
    await bus.names()
    sent = await bus.send("eve", "@eve @newbie @ben look")
    assert sent["delivery"] == {"to": [BEN], "unresolved": ["eve", "newbie"]}
    await bus.names({**AGENTS, "new-2026": ["newbie"], "eve-2026": ["eve"]}, revision=11)
    # eve wrote it: no row for the own message.
    assert await bus.to(sent["id"]) == {BEN: "address", "new-2026": "late_name"}
    assert (await bus.conn()).execute("SELECT COUNT(*) FROM a2a_unresolved").fetchone()[0] == 0


@bus_test
async def test_unknown_name_waits_24_hours_at_most(bus):
    await bus.names()
    sent = await bus.send("ann", "@newbie look")
    conn = await bus.conn()
    for age in (24 * 3600 + 60, -365 * 24 * 3600):
        conn.execute("UPDATE a2a_unresolved SET created_at = ?", (time.time() - age,))
        conn.commit()
        held = d.held_revision(conn)
        await bus.names({**AGENTS, "new-2026": ["newbie"]}, revision=held + 1)
        assert await bus.to(sent["id"]) == {}, age
        await bus.names(revision=held + 2)
        sent = await bus.send("ann", "@newbie look")


@bus_test
async def test_a_secret_is_not_kept_as_an_unknown_name(bus):
    await bus.names()
    # The secret filter hides the value; what is left of the line may be stored.
    secret = "ghp_" + "a1B2c3D4e5F6g7H8i9J0" * 2
    sent = await bus.send("ann", f"@{secret[:40]} @newbie")
    assert sent["delivery"]["unresolved"] == ["newbie"]
    names = [r[0] for r in (await bus.conn()).execute("SELECT name FROM a2a_unresolved")]
    assert names == ["newbie"]


@bus_test
async def test_rename_changes_only_the_name_table(bus):
    await bus.names()
    old = await bus.send("cat", "@ben one")
    await bus.names({**AGENTS, BEN: ["benny"]}, revision=11)
    assert await bus.to(old["id"]) == {BEN: "address"}
    assert (await bus.send("cat", "@benny two"))["delivery"] == {"to": [BEN], "unresolved": []}
    assert (await bus.send("cat", "@ben three"))["delivery"] == {"to": [], "unresolved": ["ben"]}


@bus_test
async def test_reply_marks_handled_only_for_a_verified_sender(bus):
    await bus.names()
    sent = await bus.send("cat", "@ben please", thread="t")
    await bus.send(BEN, "done", thread="t", reply_to=str(sent["id"]))
    assert (await bus.rows(sent["id"]))[0][2] == d.WAITING
    # A name is no proof, also when the flag is set.
    await bus.send("ben", "done", thread="t", reply_to=str(sent["id"]), sender_verified=True)
    assert (await bus.rows(sent["id"]))[0][2] == d.WAITING
    await bus.send(BEN, "sum", thread="t", kind="digest", reply_to=str(sent["id"]), sender_verified=True)
    assert (await bus.rows(sent["id"]))[0][2] == d.WAITING
    await bus.send(BEN, "done", thread="t", reply_to=str(sent["id"]), sender_verified=True)
    assert (await bus.rows(sent["id"]))[0][2] == d.HANDLED


@bus_test
async def test_ack_marks_handled_together_with_acked_by(bus):
    await bus.names()
    sent = await bus.send("cat", "@ben @ann please")
    conn = await bus.conn()
    conn.execute("""CREATE TRIGGER stop BEFORE UPDATE ON a2a_delivery WHEN NEW.agent_id = 'ann-2026'
                    BEGIN SELECT RAISE(ABORT, 'stop'); END""")
    conn.commit()
    with pytest.raises(sqlite3.Error):
        await service.a2a_ack(sent["id"], ANN, data_dir=bus.dir)
    assert (await bus.rows(sent["id"]))[0][2] == d.WAITING
    data = json.loads(conn.execute("SELECT data_json FROM archive_index WHERE id = ?", (sent["id"],)).fetchone()[0])
    assert "acked_by" not in data
    await service.a2a_ack(sent["id"], BEN, data_dir=bus.dir)
    assert {r[0]: r[2] for r in await bus.rows(sent["id"])} == {ANN: d.WAITING, BEN: d.HANDLED}


@bus_test
async def test_two_acks_at_once_both_stay(bus):
    await bus.names()
    sent = await bus.send("cat", "@ben @ann please")
    archive = (await taosmd_api._ensure_stores(bus.dir))["archive"]
    async with archive._write_lock:
        acks = [asyncio.create_task(service.a2a_ack(sent["id"], who, data_dir=bus.dir)) for who in (ANN, BEN)]
        await asyncio.sleep(0.05)
    await asyncio.gather(*acks)
    assert sorted((await archive.get_event(sent["id"]))["data"]["acked_by"]) == [ANN, BEN]
    assert {r[2] for r in await bus.rows(sent["id"])} == {d.HANDLED}


@bus_test
async def test_an_ack_from_before_the_row_counts(bus):
    await bus.names()
    late = await bus.send("cat", "@newbie please")
    await service.a2a_ack(late["id"], BEN, data_dir=bus.dir)
    await bus.names({**AGENTS, BEN: ["ben", "newbie"]}, revision=11)
    assert await bus.rows(late["id"]) == [(BEN, late["id"], d.HANDLED, "late_name")]
    old = await bus.old_version_writes("cat", "@ben @ann", acked_by=[ANN, 5])
    assert {r[0]: r[2] for r in await bus.rows(old)} == {ANN: d.HANDLED, BEN: d.WAITING}


@bus_test
async def test_an_id_is_never_renamed(bus):
    await bus.names()
    await bus.send("ann", "one", thread="t")
    await bus.send("ben", "two", thread="t")
    by_id = await bus.send(ANN, "three", thread="t")
    # Ann left, and Cat has her id as a name.
    await bus.names({BEN: ["ben"], CAT: ["cat", ANN]}, revision=11)
    assert (await bus.send("ben", "four", thread="t"))["delivery"]["to"] == []
    assert (await bus.send("ben", "five", thread="t", reply_to=str(by_id["id"])))["delivery"]["to"] == []
    # Ann is back.
    await bus.names({ANN: ["ann"], BEN: ["ben"]}, revision=12)
    assert (await bus.send("ben", "six", thread="t", reply_to=str(by_id["id"])))["delivery"]["to"] == [ANN]


@bus_test
async def test_half_surrogates_do_not_stop_a_send(bus):
    await bus.names()
    assert (await bus.send("ag\ud800", "@ben hello \udfff"))["delivery"]["to"] == [BEN]
    await bus.send("ben", "no name in here", thread="t\ud800")
    assert (await bus.send("ag\ud800", "none here", thread="t\ud800"))["delivery"]["to"] == [BEN]
    # They take one place each when the first 300 characters are counted.
    assert (await bus.send("cat", "\ud800" * 50 + " @ben", thread="general"))["delivery"]["to"] == [BEN]


@bus_test
async def test_failure_in_a_row_leaves_no_message(bus):
    await bus.names()
    conn = await bus.conn()
    conn.execute("CREATE TRIGGER stop BEFORE INSERT ON a2a_delivery BEGIN SELECT RAISE(ABORT, 'stop'); END")
    conn.commit()
    with pytest.raises(sqlite3.Error):
        await bus.send("ann", "@ben lost")
    assert conn.execute("SELECT COUNT(*) FROM archive_index WHERE event_type = 'a2a'").fetchone()[0] == 0
    conn.execute("DROP TRIGGER stop")
    conn.commit()
    assert (await bus.send("ann", "@ben again"))["delivery"]["to"] == [BEN]


@bus_test
async def test_failure_in_the_decision_leaves_no_raw_line(bus):
    await bus.names()
    archive = (await taosmd_api._ensure_stores(bus.dir))["archive"]
    before = sum(p.stat().st_size for p in archive._archive_dir.rglob("*.jsonl"))
    archive._conn.execute("ALTER TABLE a2a_name RENAME TO gone")
    with pytest.raises(sqlite3.Error):
        await bus.send("ann", "@ben lost")
    archive._conn.execute("ALTER TABLE gone RENAME TO a2a_name")
    assert sum(p.stat().st_size for p in archive._archive_dir.rglob("*.jsonl")) == before


@bus_test
async def test_ack_of_a_non_a2a_event_raises_and_changes_nothing(bus):
    await bus.names()
    await bus.send(ANN, "one", thread="t")
    # A non-a2a event with an id a2a_ack is handed.
    db = sqlite3.connect(f"{bus.dir}/archive-index.db")
    with db:
        cur = db.execute(
            """INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path,
               line_number, data_json) VALUES (?, 'note', 'ann', 'general', '', 'x', 0, '{"acked_by": []}')""",
            (time.time(),))
        other = cur.lastrowid
    db.close()
    before = (await bus.conn()).execute(
        "SELECT data_json FROM archive_index WHERE id = ?", (other,)).fetchone()[0]
    with pytest.raises(ValueError):
        await service.a2a_ack(other, BEN, data_dir=bus.dir)
    after = (await bus.conn()).execute(
        "SELECT data_json FROM archive_index WHERE id = ?", (other,)).fetchone()[0]
    assert after == before


@bus_test
async def test_messages_of_an_older_version_get_rows_at_open(bus):
    await bus.names()
    await bus.send("ann", "first")
    old = await bus.old_version_writes("ann", "@ben while the old one ran")
    assert await bus.to(old) == {BEN: "address"}
    assert not d.has_gap(await bus.conn())


@bus_test
async def test_gap_is_filled_by_the_next_send_with_the_old_names(bus):
    await bus.names()
    archive = (await taosmd_api._ensure_stores(bus.dir))["archive"]

    def beside(body):
        db = sqlite3.connect(archive._index_path)
        with db:
            cur = db.execute(
                """INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path,
                   line_number, data_json) VALUES (?, 'a2a', 'ann', 'general', '', 'x', 0, ?)""",
                (time.time(), json.dumps({"from": "ann", "body": body})))
        db.close()
        return cur.lastrowid

    one = beside("@ben one")
    # Another event in between must not close the gap.
    await service.admin_a2a_rename_channel("x", "y", data_dir=bus.dir)
    assert await bus.to(one) == {}
    await bus.send("cat", "next")
    assert await bus.to(one) == {BEN: "address"}
    # A new list: the message was written while "ben" was still BEN.
    two = beside("@ben two")
    await bus.names({ANN: ["ann"], CAT: ["ben"]}, revision=11)
    assert await bus.to(two) == {BEN: "address"}


@bus_test
async def test_gap_skips_imported_messages(bus):
    await bus.names()
    await bus.reopen()
    message_id = await bus.old_version_writes("ann", "@ben imported")
    db = sqlite3.connect(f"{bus.dir}/archive-index.db")
    with db:
        db.execute("INSERT INTO a2a_import_dedup (key, row_id) VALUES ('k', ?)", (message_id,))
    db.close()
    assert await bus.rows() == []


@bus_test
async def test_rebuild_keeps_rows_and_makes_no_new_mail(bus):
    await bus.names()
    sent = await bus.send("ann", "@ben one")
    archive = (await taosmd_api._ensure_stores(bus.dir))["archive"]
    # A line without a seq gets a new, higher id at a rebuild.
    day = next(archive._archive_dir.rglob("*.jsonl"))
    archive._current_file.close()
    archive._current_file, archive._current_date = None, ""
    with open(day, "a") as f:
        f.write(json.dumps({"timestamp": 5.0, "event_type": "a2a", "agent_name": "ann", "app_id": "general",
                            "summary": "", "data": {"from": "ann", "body": "@ben very old"}}) + "\n")
    await archive.rebuild()
    await bus.send("ann", "next")
    assert [r[:2] for r in await bus.rows()] == [(BEN, sent["id"])]


# ---------------------------------------------------------------------------
# late names and late answers
# ---------------------------------------------------------------------------

@bus_test
async def test_late_name_uses_the_sender_as_he_was_in_the_thread(bus):
    await bus.names()
    sent = await bus.send(ANN, "@newbie look", thread="t")
    # ANN leaves the list and CAT takes the name "newbie" and ANN's id.
    await bus.names({BEN: ["ben"], CAT: ["cat", ANN, "newbie"]}, revision=11)
    # The message was written by ANN (a permanent id). It is for CAT now, not ANN.
    assert await bus.to(sent["id"]) == {CAT: "late_name"}
    # The other side: when ANN herself gets the unknown name there is no row for her.
    await bus.names({BEN: ["ben"], ANN: ["ann"], CAT: ["cat", "newbie"]}, revision=12)
    sent2 = await bus.send(ANN, "@later look too", thread="t")
    assert sent2["delivery"]["unresolved"] == ["later"]
    await bus.names({BEN: ["ben"], ANN: ["ann", "later"], CAT: ["cat", "newbie"]}, revision=13)
    assert await bus.to(sent2["id"]) == {}
    assert await bus.to(sent["id"]) == {CAT: "late_name"}


@bus_test
async def test_late_name_marks_the_row_handled_only_for_a_verified_reply(bus):
    await bus.names()
    sent = await bus.send(CAT, "@newbie please", thread="t")
    # BEN answers. Verified: the answer is remembered even though BEN had no row.
    await bus.send(BEN, "done", thread="t", reply_to=str(sent["id"]), sender_verified=True)
    # Then BEN gets the name "newbie": the row is handled.
    await bus.names({BEN: ["ben", "newbie"], CAT: ["cat"]}, revision=11)
    assert {r[0]: r[2] for r in await bus.rows(sent["id"])} == {BEN: d.HANDLED}
    # Not verified: nothing is remembered, and the row waits. A new thread each time:
    # in a talk between two BEN has a row from the start.
    conn = await bus.conn()

    def answered(message_id):
        return [r[0] for r in conn.execute(
            "SELECT agent_id FROM a2a_answered WHERE message_id = ?", (message_id,))]

    sent2 = await bus.send(CAT, "@second please", thread="t2")
    await bus.send(BEN, "done", thread="t2", reply_to=str(sent2["id"]))
    assert answered(sent2["id"]) == []
    await bus.names({BEN: ["ben", "newbie", "second"], CAT: ["cat"]}, revision=12)
    assert {r[0]: r[2] for r in await bus.rows(sent2["id"])} == {BEN: d.WAITING}
    # After 24 hours and another list the answer is gone with the unknown name.
    sent3 = await bus.send(CAT, "@third please", thread="t3")
    await bus.send(BEN, "done", thread="t3", reply_to=str(sent3["id"]), sender_verified=True)
    assert answered(sent3["id"]) == [BEN]
    age = 24 * 3600 + 60
    conn.execute("UPDATE a2a_unresolved SET created_at = ?", (time.time() - age,))
    conn.commit()
    held = d.held_revision(conn)
    await bus.names({BEN: ["ben", "newbie"], CAT: ["cat"], DAN: ["dan"]}, revision=held + 1)
    assert conn.execute("SELECT COUNT(*) FROM a2a_answered").fetchone()[0] == 0


@bus_test
async def test_hidden_message_is_not_named_in_the_answer(bus):
    await bus.names()
    await bus.send(DAN, "third", thread="t")
    first = await bus.send(ANN, "hi", thread="t")
    sent = await bus.send(BEN, "answer", thread="t", reply_to=str(first["id"]))
    # The reply carries the hidden author's row; it is kept.
    assert {r[0]: (r[2], r[3]) for r in await bus.rows(sent["id"])}[ANN] == (d.WAITING, "reply")
    await service.admin_a2a_supersede_message(first["id"], data_dir=bus.dir)
    # A reply to the hidden message still writes the row but not in the answer.
    again = await bus.send(BEN, "answer again", thread="t", reply_to=str(first["id"]))
    assert {r[0]: (r[2], r[3]) for r in await bus.rows(again["id"])}[ANN] == (d.WAITING, "reply")
    assert again["delivery"]["to"] == []
    # A normal message still names the author.
    ok = await bus.send(ANN, "plain", thread="t2")
    reply = await bus.send(BEN, "answer", thread="t2", reply_to=str(ok["id"]))
    assert reply["delivery"]["to"] == [ANN]


@bus_test
async def test_deleted_channel_is_not_named_in_the_answer(bus):
    await bus.names()
    await bus.send(DAN, "third", thread="gone")
    first = await bus.send(ANN, "hi", thread="gone")
    sent = await bus.send(BEN, "answer", thread="gone", reply_to=str(first["id"]))
    assert {r[0]: (r[2], r[3]) for r in await bus.rows(sent["id"])}[ANN] == (d.WAITING, "reply")
    # The channel is deleted: a2a_send still takes a message for it.
    await service.admin_a2a_delete_channel("gone", data_dir=bus.dir)
    gone = await bus.send(BEN, "answer again", thread="gone", reply_to=str(first["id"]))
    # The row is there, but the answer of the new reply must not name the author.
    assert {r[0]: (r[2], r[3]) for r in await bus.rows(gone["id"])}[ANN] == (d.WAITING, "reply")
    assert gone["delivery"]["to"] == []


@bus_test
async def test_plain_message_in_a_deleted_channel_names_nobody_from_before(bus):
    await bus.names()
    await bus.send(ANN, "hi", thread="gone")
    before = await bus.send(BEN, "plain", thread="gone")
    assert before["delivery"]["to"] == [ANN]
    # A reply to his own hidden message: the channel can still be read, so ANN is named.
    await service.admin_a2a_supersede_message(before["id"], data_dir=bus.dir)
    own = await bus.send(BEN, "again", thread="gone", reply_to=str(before["id"]))
    assert own["delivery"]["to"] == [ANN]
    await service.admin_a2a_delete_channel("gone", data_dir=bus.dir)
    after = await bus.send(BEN, "plain", thread="gone")
    assert await bus.to(after["id"]) == {ANN: "one_to_one"}
    assert after["delivery"]["to"] == []
    # An @name is what the sender wrote himself, so it is still answered.
    named = await bus.send(BEN, "@ann look", thread="gone")
    assert named["delivery"]["to"] == [ANN]


# ---------------------------------------------------------------------------
# the list itself
# ---------------------------------------------------------------------------

def _refused(body, status):
    with pytest.raises(d.NamesRefused) as err:
        _read(body)
    assert err.value.status == status, str(err.value)
    return str(err.value)


def test_list_refuses_other_keys_and_other_statements():
    text = _b64(_payload())
    _refused(_posted(text, _signature(text, key=OTHER_KEY)), 401)
    for over in ({"aud": "bus-2"}, {"aud": [BUS]}, {"iss": "x"}, {"typ": "x"}, {"sub": ANN}):
        _refused(_posted(_payload(**over)), 401)
    # The content was changed after signing.
    _refused({**_posted(text), "payload": _b64(_payload(revision=11))}, 401)


def test_only_the_protected_header_says_the_algorithm():
    text = _b64(_payload())
    _refused(_posted(text, _signature(text, header={"alg": "none"}, alg="EdDSA")), 401)
    _refused(_posted(text, _signature(text, header={"alg": "EdDSA", "crit": ["x"]})), 401)
    # Unknown algorithms and broken entries beside a good one do not matter.
    good = _signature(text)
    later = {"alg": "ML-DSA-65", "protected": _b64({"alg": "ML-DSA-65"}), "signature": "AAAA"}
    assert _read(_posted(text, later, {"protected": 5}, "x", good)).agents == 4


def test_token_is_no_list_and_list_is_no_token():
    protected, payload, signature = _token(ANN, typ="taos-a2a-names", aud=BUS, revision=1, agents=[]).split(".")
    _refused({"v": 1, "payload": payload, "signatures": [{"protected": protected, "signature": signature}]}, 401)
    body = _posted(_payload())
    entry = body["signatures"][0]
    with pytest.raises(registry_auth.AuthError):
        registry_auth.authorize_sender(
            f"{entry['protected']}.{body['payload']}.{entry['signature']}", "",
            public_key=PUB_PEM, revoked=set(), bus_id=BUS)


@pytest.mark.parametrize("agents", [
    {ANN: ["x"], BEN: ["X"]},          # one name, two agents
    {ANN: [BEN], BEN: []},             # the id of somebody else as a name
    {BEN: [], ANN: ["@ben-2026"]},
    {ANN: ["human:jay"]}, {"HUMAN:jay": []}, {ANN: ["@ｈｕｍａｎ:jay"]},
    {ANN: [""]}, {ANN: ["@"]}, {ANN: [" a"]}, {ANN: ["a\nb"]}, {ANN: ["x" * 201]}, {ANN: [5]}, {"@ann": []},
])
def test_bad_names_are_refused(agents):
    _refused(_posted(_payload(agents)), 400)


def test_bad_shapes_are_refused():
    good = _posted(_payload())
    for bad in ({**good, "v": 2}, {**good, "v": True}, {**good, "signatures": []}, {**good, "signatures": [{}] * 9},
                {**good, "payload": "a b"}, {**good, "payload": 5}, {**good, "payload": _b64(b"[1]")}):
        _refused(bad, 400)
    for over in ({"revision": True}, {"revision": 0}, {"revision": 1.5}, {"revision": 2**60}, {"agents": {}},
                 {"agents": [{"agent_id": ANN}]}, {"agents": [{"agent_id": ANN, "names": []}] * 2},
                 {"agents": [{"agent_id": f"a{i}", "names": []} for i in range(10_001)]},
                 {"filler": "x" * 1_000_000}):
        _refused(_posted({**_payload(), **over}), 400)
    for raw in (b"", b"[]", b"\xff", b"[" * 100_000, b"9" * 5000):
        with pytest.raises(d.NamesRefused):
            d.read_name_list(raw, public_key=lambda: PUB_PEM, bus_id=BUS)


@bus_test
async def test_revisions(bus):
    assert await bus.names(revision=10) == {"revision": 10, "agents": 4, "changed": True}
    assert (await bus.names(revision=10))["changed"] is False
    for agents, revision in (({ANN: ["ann"]}, 10), (None, 9)):
        with pytest.raises(d.NamesRefused) as err:
            await bus.names(agents, revision)
        assert (err.value.status, err.value.held) == (409, 10)
    assert (await bus.send("ann", "@ben"))["delivery"]["to"] == [BEN]


@bus_test
async def test_a_clock_that_was_a_year_ahead(bus):
    year = 365 * 24 * 3600
    now = int(time.time())
    await bus.names(revision=now)
    with pytest.raises(d.NamesRefused) as err:
        await bus.names(revision=now + year)
    assert err.value.status == 400
    assert (await bus.names({ANN: []}, revision=now + 5))["changed"]
    # Both clocks were wrong and the list went in: later ones must still get in.
    archive = (await taosmd_api._ensure_stores(bus.dir))["archive"]
    ahead = _read(_posted(_payload(revision=now + year)))
    await archive.a2a_transaction(lambda c: d.accept_name_list(c, ahead, d.Threads(), now + year))
    assert (await bus.names({ANN: ["ann"]}, revision=now + year + 1))["changed"]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": PUB_PEM})
    if url.endswith("grants"):
        return json.dumps({"grants": [{"canonical_id": ANN, "scope": "a2a_send"}]})
    return "[]"


class Server:
    def __init__(self, tmp_path, *, bus_id=BUS, verifier=True, token=None):
        self.dir = str(tmp_path / "srv")
        (tmp_path / "srv").mkdir()
        if token:
            cfg.set_server_token(token, data_dir=self.dir)
        self.httpd = http_server.make_server(
            "127.0.0.1", 0, data_dir=self.dir,
            verifier=registry_auth.verifier_from_url("http://r", opener=_opener, bus_id=bus_id) if verifier else None,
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

    def states(self, message_id):
        db = sqlite3.connect(f"{self.dir}/archive-index.db")
        try:
            return dict(db.execute("SELECT agent_id, state FROM a2a_delivery WHERE message_id = ?", (message_id,)))
        finally:
            db.close()


def test_http_list_send_and_verified_reply(tmp_path):
    with Server(tmp_path) as srv:
        assert srv.post("/a2a/names", _posted(_payload())) == (200, {"revision": 10, "agents": 4, "changed": True})
        status, body = srv.post("/a2a/names", _posted(_payload(revision=9)))
        assert (status, body["held_revision"]) == (409, 10)
        assert srv.post("/a2a/names", _posted(_payload(), key=OTHER_KEY))[0] == 401
        # A list is no token for the routes that need one.
        body = _posted(_payload())
        entry = body["signatures"][0]
        as_token = f"{entry['protected']}.{body['payload']}.{entry['signature']}"
        assert srv.post("/a2a/ack", {"message_id": 1}, token=as_token)[0] == 401

        status, sent = srv.post("/a2a/send", {"from": "cat", "body": "please", "recipient": "ben", "thread": "t"})
        assert (status, sent["recipient"], sent["delivery"]["to"]) == (200, "ben", [BEN])
        for wrong in (5, "x" * 201, "x\ud800"):
            assert srv.post("/a2a/send", {"from": "cat", "body": "x", "recipient": wrong})[0] == 400
        status, unnamed = srv.post("/a2a/send", {"from": "cat", "body": "x", "recipient": ""})
        assert status == 200 and "recipient" not in unnamed
        reply = {"from": BEN, "body": "done", "thread": "t", "reply_to": str(sent["id"])}
        assert srv.post("/a2a/send", reply)[0] == 200  # "as ben", in warn mode
        assert srv.states(sent["id"]) == {BEN: d.WAITING}
        # ben has no grant: warned, but the token still proves who it is.
        assert srv.post("/a2a/send", reply, token=_token(BEN))[0] == 200
        assert srv.states(sent["id"]) == {BEN: d.HANDLED}


def test_http_answer_is_the_same_without_channel_access(tmp_path):
    with Server(tmp_path) as srv:
        srv.post("/a2a/names", _posted(_payload()))
        # Ben is no member of the one and may not read the other.
        assert srv.post("/a2a/threads", {"thread": "members", "participants": [ANN]}, token=_token(ANN))[0] == 200
        cfg.set_acl("closed", read=[ANN], data_dir=srv.dir)
        for thread in ("members", "closed", "open"):
            mail = {"from": ANN, "body": "@ben @x hi", "thread": thread}
            assert srv.post("/a2a/send", mail, token=_token(ANN))[1]["delivery"] == {"to": [BEN], "unresolved": ["x"]}
            shown = srv.get(f"/a2a/messages?thread={thread}", token=_token(BEN))[1].get("messages")
            assert bool(shown) == (thread == "open"), thread


def test_http_answer_does_not_say_who_wrote_in_a_channel_the_sender_cannot_read(tmp_path):
    with Server(tmp_path) as srv:
        srv.post("/a2a/names", _posted(_payload()))
        cfg.set_acl("closed", read=[ANN], data_dir=srv.dir)
        for thread, told in (("closed", []), ("open", [ANN])):
            first = srv.post("/a2a/send", {"from": ANN, "body": "hi", "thread": thread}, token=_token(ANN))[1]
            for more in ({}, {"reply_to": str(first["id"])}):
                mail = {"from": BEN, "body": "hello", "thread": thread, **more}
                status, sent = srv.post("/a2a/send", mail, token=_token(BEN))
                assert (status, sent["delivery"]) == (200, {"to": told, "unresolved": []}), (thread, more)
                assert srv.states(sent["id"]) == {ANN: d.WAITING}
        # What the sender wrote itself is no secret.
        mail = {"from": BEN, "body": "@ann hello", "thread": "closed"}
        assert srv.post("/a2a/send", mail, token=_token(BEN))[1]["delivery"]["to"] == [ANN]


def test_http_ack_marks_the_row_handled(tmp_path):
    with Server(tmp_path) as srv:
        srv.post("/a2a/names", _posted(_payload()))
        sent = srv.post("/a2a/send", {"from": ANN, "body": "@ben @cat hi", "thread": "t"}, token=_token(ANN))[1]
        assert srv.post("/a2a/ack", {"message_id": sent["id"]}, token=_token(BEN))[0] == 200
        assert srv.states(sent["id"]) == {BEN: d.HANDLED, CAT: d.WAITING}


def test_http_a_forwarding_server_keeps_its_own_read_check(tmp_path, monkeypatch):
    """The other server lets the sender read the channel, this one does not."""
    class Remote:
        async def a2a_send(self, sender, body, *, thread, **more):
            return {"id": 7, "from": sender, "thread": thread, "delivery": {"to": [ANN], "unresolved": []}}

    with Server(tmp_path) as srv:
        cfg.set_acl("closed", read=[ANN], data_dir=srv.dir)
        monkeypatch.setattr(service, "_get_remote", lambda data_dir: Remote())
        for thread, told in (("closed", None), ("open", {"to": [ANN], "unresolved": []})):
            mail = {"from": BEN, "body": "hello", "thread": thread}
            status, sent = srv.post("/a2a/send", mail, token=_token(BEN))
            assert (status, sent["id"], sent.get("delivery")) == (200, 7, told), thread


def test_http_route_needs_no_server_token_but_a_registry_and_a_bus_id(tmp_path):
    for name, kw, status in (("a", {"token": "secret"}, 200), ("b", {"bus_id": None}, 401), ("c", {"verifier": False}, 401)):
        (tmp_path / name).mkdir()
        with Server(tmp_path / name, **kw) as srv:
            assert srv.post("/a2a/names", _posted(_payload()))[0] == status, name
            if "token" in kw:
                for path in ("/a2a/send", "/a2a/names/x", "/a2a/namesx"):
                    assert srv.post(path, {"from": "a", "body": "b"})[0] == 401, path


def test_http_the_registry_key_is_fetched_only_for_a_list_of_this_bus(tmp_path, monkeypatch):
    fetched = []

    def opener(url, token=None):
        fetched.append(url)
        raise OSError("registry down")

    monkeypatch.setitem(globals(), "_opener", opener)
    with Server(tmp_path) as srv:
        fetched.clear()
        junk = [b"{", b"[]", {"v": 1}, _posted(_payload(typ="x")), _posted(_payload(sub=ANN)),
                _posted(_payload(iss="x")), _posted(_payload(aud="x"))]
        assert {srv.post("/a2a/names", body)[0] for body in junk} == {400, 401}
        assert fetched == []
        assert srv.post("/a2a/names", _posted(_payload()))[0] == 503
        assert len(fetched) == 1


def test_an_unreadable_registry_key_is_503():
    with pytest.raises(d.NamesRefused) as refused:
        d.read_name_list(json.dumps(_posted(_payload())).encode(), bus_id=BUS,
                         public_key=lambda: "-----BEGIN PUBLIC KEY-----\nx\n-----END PUBLIC KEY-----")
    assert refused.value.status == 503


def _raw(srv, headers: str) -> bytes:
    with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as sock:
        sock.sendall(f"POST /a2a/names HTTP/1.1\r\nHost: x\r\n{headers}\r\n".encode())
        return sock.recv(200)


def test_http_size_is_refused_before_the_body_is_read(tmp_path, monkeypatch):
    with Server(tmp_path) as srv:
        monkeypatch.setattr(d, "read_name_list", lambda *a, **k: pytest.fail("the body was looked at"))
        for value in ("Content-Length: 1500001\r\n", "Content-Length: 0\r\n", "Content-Length: -5\r\n",
                      "Content-Length: 1_0\r\n", "Content-Length: x\r\n", "Transfer-Encoding: chunked\r\n", ""):
            # No body follows: an answer means that nobody waited for it.
            assert b" 400 " in _raw(srv, value), value


def test_http_a_thousand_bad_lists_write_few_log_lines(tmp_path, caplog):
    bad = json.dumps(_posted(_payload(), key=OTHER_KEY)).encode()
    with Server(tmp_path) as srv, caplog.at_level(logging.INFO):
        caplog.clear()
        assert {srv.post("/a2a/names", bad)[0] for _ in range(1000)} == {401}
        assert len(caplog.records) <= 5
        assert "list refused" in caplog.text


def test_refusal_log_says_how_many_were_left_out(caplog):
    now = [0.0]
    log = d.RefusalLog(logging.getLogger("t"), clock=lambda: now[0])
    for _ in range(5):
        log.refused("x")
    now[0] = 61
    log.refused("y")
    assert [r.getMessage() for r in caplog.records] == [
        "a2a names: list refused: x (0 more refused since the last line)",
        "a2a names: list refused: y (4 more refused since the last line)"]


# ---------------------------------------------------------------------------
# work per send
# ---------------------------------------------------------------------------

@bus_test
async def test_send_does_no_more_work_in_a_large_store(bus):
    """Counts the steps SQLite takes, not the time, so a busy machine changes nothing."""
    conn = await bus.conn()

    def fill(count):
        conn.executemany(
            """INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path, line_number,
               data_json) VALUES (?, 'a2a', ?, ?, '', 'x', 0, '{"body": "x"}')""",
            ((float(i), f"a{i % 100}", f"t{i % 50}") for i in range(count)))
        conn.commit()

    async def work():
        """The median of ten sends, in units of ten steps."""
        # The first send also takes in the rows that were written past the bus.
        await bus.send("a1", "@a2 @a3 first", thread="t1")
        counts = []
        for i in range(10):
            ticks = []
            conn.set_progress_handler(lambda: ticks.append(1), 10)
            try:
                await bus.send("a1", f"@a2 @a3 hello {i}", thread="t1", reply_to=str(i + 1))
            finally:
                conn.set_progress_handler(None, 0)
            counts.append(len(ticks))
        return sorted(counts)[5]

    fill(1_000)
    plain = await work()
    await bus.names({f"a{i}-id": [f"a{i}"] for i in range(200)})
    small = await work()
    fill(20_000)
    large = await work()
    assert plain > 0
    assert small <= 5 * plain
    assert large <= 2 * small


# ---------------------------------------------------------------------------
# delivery rows from before the first name list
# ---------------------------------------------------------------------------

@bus_test
async def test_link_tables_exist_after_open(bus):
    await bus.send("ann", "hello")
    conn = await bus.conn()
    for table in ("a2a_link", "a2a_link_replaced", "a2a_retry"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


@bus_test
async def test_add_old_rows_for_messages_before_the_first_list(bus):
    await bus.send("ann", "x")
    one = await bus.old_version_writes("cat", "@ben @ann one")
    two = await bus.old_version_writes("cat", "@ben two")
    three = await bus.old_version_writes("cat", "@ben three")
    await bus.names()
    four = (await bus.send("cat", "@ben four"))["id"]
    assert await bus.to(four) == {BEN: "address"}
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, one, threads) == 2
    assert await bus.to(two) == {BEN: "address"}
    assert await bus.to(three) == {BEN: "address"}
    assert await bus.to(one) == {}
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ?", (ANN,)).fetchone()[0] == 0
    assert d.add_old_rows(conn, BEN, one, threads) == 0
    row = conn.execute("SELECT value FROM archive_settings WHERE key = ?", (d.SEEN_TO_KEY,)).fetchone()
    assert int(row[0]) == four


@bus_test
async def test_add_old_rows_marks_acks_and_skips_import_and_admin(bus):
    await bus.send("ann", "x")
    old = await bus.old_version_writes("cat", "@ben old please", acked_by=[BEN])
    imported = await bus.old_version_writes("cat", "@ben imported")
    admin = await bus.old_version_writes("cat", "@ben admin", admin_action="rename")
    db = sqlite3.connect(f"{bus.dir}/archive-index.db")
    with db:
        db.execute("INSERT INTO a2a_import_dedup (key, row_id) VALUES ('k', ?)", (imported,))
    db.close()
    await bus.names()
    conn = await bus.conn()
    assert d.add_old_rows(conn, BEN, 0, d.Threads()) == 1
    assert conn.execute("SELECT state FROM a2a_delivery WHERE message_id = ?", (old,)).fetchone()[0] == d.HANDLED
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE message_id IN (?, ?)", (imported, admin)).fetchone()[0] == 0


@bus_test
async def test_add_old_rows_changes_no_row_that_exists(bus):
    await bus.send("ann", "x")
    old = await bus.old_version_writes("cat", "@ben @ann old please")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, ANN, 0, threads) == 1
    conn.execute("UPDATE archive_index SET data_json = json_set(data_json, '$.acked_by', json(?)) WHERE id = ?",
                 (json.dumps([ANN, BEN]), old))
    conn.commit()
    assert d.add_old_rows(conn, ANN, 0, threads) == 0
    assert d.add_old_rows(conn, BEN, 0, threads) == 1
    states = dict(conn.execute("SELECT agent_id, state FROM a2a_delivery WHERE message_id = ?", (old,)))
    assert states == {ANN: d.WAITING, BEN: d.HANDLED}
    assert d.add_old_rows(conn, "nobody-id", 0, threads) == 0


@bus_test
async def test_add_old_rows_needs_a_list_and_the_key(bus):
    await bus.send("ann", "x")
    await bus.old_version_writes("cat", "@ben hello")
    conn = await bus.conn()
    assert d.add_old_rows(conn, BEN, 0, d.Threads()) == 0
    await bus.names()
    conn.execute("DELETE FROM archive_settings WHERE key = ?", (d.ROWS_FROM_KEY,))
    conn.commit()
    assert d.add_old_rows(conn, BEN, 0, d.Threads()) == 0


@bus_test
async def test_use_acks_without_rows(bus):
    await bus.names()
    sent = await bus.send("cat", "@ben @ann please")
    conn = await bus.conn()
    conn.execute("UPDATE archive_index SET data_json = ? WHERE id = ?",
                 (json.dumps({"acked_by": [BEN]}), sent["id"]))
    conn.commit()
    assert d.use_acks_without_rows(conn, BEN, 1000.0) == 1
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                        (BEN, sent["id"])).fetchone()[0] == d.HANDLED
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                        (ANN, sent["id"])).fetchone()[0] == d.WAITING
    assert d.use_acks_without_rows(conn, BEN, 1000.0) == 0
    again = await bus.send("cat", "@ben @ann please")
    conn.execute("UPDATE archive_index SET data_json = ? WHERE id = ?",
                 (json.dumps({"acked_by": ["ben"]}), again["id"]))
    conn.commit()
    assert d.use_acks_without_rows(conn, BEN, 1000.0) == 0
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                        (BEN, again["id"])).fetchone()[0] == d.WAITING


@bus_test
async def test_add_old_rows_with_five_thousand_old_messages(bus):
    await bus.send("ann", "x")
    db = sqlite3.connect(f"{bus.dir}/archive-index.db")
    with db:
        db.executemany(
            """INSERT INTO archive_index (timestamp, event_type, agent_name, app_id, summary, file_path, line_number,
               data_json) VALUES (?, 'a2a', 'cat', 'general', '', 'x', 0, ?)""",
            ((time.time(), json.dumps({"from": "cat", "body": f"@ben message {i}"})) for i in range(5_000)))
    db.close()
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    start = time.perf_counter()
    assert d.add_old_rows(conn, BEN, 0, threads) == 5_000
    assert time.perf_counter() - start < 5.0
    assert d.add_old_rows(conn, BEN, 0, threads) == 0


# ---------------------------------------------------------------------------
# delivery rows from before the first name list: one_to_one counts only who
# wrote before
# ---------------------------------------------------------------------------

@bus_test
async def test_add_old_rows_one_to_one_counts_only_writers_before(bus):
    """a. ben, then cat, then ann write without a name; cat's message is for ben."""
    await bus.send("ann", "x")
    await bus.old_version_writes("ben", "hi", thread="talk")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.old_version_writes("ann", "hi", thread="talk")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, 0, threads) == 1
    assert await bus.to(cat_msg) == {BEN: "one_to_one"}


@bus_test
async def test_add_old_rows_one_to_one_excludes_joined_later(bus):
    """b. cat writes, then ben writes; cat's message is from before ben -> 0 rows."""
    await bus.send("ann", "x")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.old_version_writes("ben", "hi", thread="talk")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, 0, threads) == 0
    assert await bus.to(cat_msg) == {}


@bus_test
async def test_add_old_rows_start_after_counts_writers_before(bus):
    """c. as a, with ben's message id as start_after: still 1, cat's message."""
    await bus.send("ann", "x")
    ben_msg = await bus.old_version_writes("ben", "hi", thread="talk")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.old_version_writes("ann", "hi", thread="talk")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, ben_msg, threads) == 1
    assert await bus.to(cat_msg) == {BEN: "one_to_one"}


@bus_test
async def test_add_old_rows_imported_writer_counts_before(bus):
    """d. ben's imported line then cat writes: ben gets the row."""
    await bus.send("ann", "x")
    imported = await bus.old_version_writes("ben", "imported", thread="talk")
    db = sqlite3.connect(f"{bus.dir}/archive-index.db")
    with db:
        db.execute("INSERT INTO a2a_import_dedup (key, row_id) VALUES ('k', ?)", (imported,))
    db.close()
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, 0, threads) == 1
    assert await bus.to(cat_msg) == {BEN: "one_to_one"}


@bus_test
async def test_add_old_rows_admin_writer_does_not_count(bus):
    """d. an admin event of ben instead: no row for cat's message."""
    await bus.send("ann", "x")
    await bus.old_version_writes("ben", "admin", thread="talk", admin_action="rename")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.names()
    conn = await bus.conn()
    threads = d.Threads()
    assert d.add_old_rows(conn, BEN, 0, threads) == 0
    assert await bus.to(cat_msg) == {}


@bus_test
async def test_add_old_rows_renamed_channel_is_one_thread(bus):
    """e. ben writes in old-talk, cat in talk; a renamed channel is one thread."""
    await bus.send("ann", "x")
    await bus.old_version_writes("ben", "hi", thread="old-talk")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.names()

    class TalkThreads(d.Threads):
        _aliases = {"old-talk": "talk"}

    conn = await bus.conn()
    assert d.add_old_rows(conn, BEN, 0, TalkThreads()) == 1
    assert await bus.to(cat_msg) == {BEN: "one_to_one"}


@bus_test
async def test_fill_gap_counts_only_writers_before(bus):
    """f. fill_gap: names() first, then ben, cat, ann write in talk; cat's message is for ben, ben's has none."""
    await bus.send("ann", "x")
    await bus.names()
    ben_msg = await bus.old_version_writes("ben", "hi", thread="talk")
    cat_msg = await bus.old_version_writes("cat", "hi", thread="talk")
    await bus.old_version_writes("ann", "hi", thread="talk")
    await bus.send("dan", "x")
    assert await bus.to(cat_msg) == {BEN: "one_to_one"}
    assert await bus.to(ben_msg) == {}
