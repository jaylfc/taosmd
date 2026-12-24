"""The store side of an agent's link: claim, hand over, report and retry.

Uses an in-memory sqlite database, a plain number as the clock and no sleep,
network or server. One test for each point of the card.
"""

from __future__ import annotations

import sqlite3

import pytest

from taosmd import a2a_delivery as d
from taosmd import a2a_link as l

WAITING, HANDED, IN_SESSION, HANDLED, FAILED, HISTORY = d.WAITING, d.HANDED, d.IN_SESSION, d.HANDLED, d.FAILED, d.HISTORY


def connect(row_factory=None):
    conn = sqlite3.connect(":memory:")
    if row_factory is not None:
        conn.row_factory = row_factory
    conn.executescript(d.SCHEMA + l.SCHEMA)
    return conn


def put(conn, agent_id, message_id, state=WAITING, attempt=0, next_try_at=None, generation=0,
        possible_repeat=0, reason="r", created_at=0.0):
    conn.execute(
        "INSERT INTO a2a_delivery (agent_id, message_id, state, reason, attempt, possible_repeat, generation,"
        " next_try_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (agent_id, message_id, state, reason, attempt, possible_repeat, generation, next_try_at, created_at))


# ---------------------------------------------------------------------------
# 990 waiting rows, allow_many=True: hand over and confirm in a loop
# ---------------------------------------------------------------------------

def test_nine_hundred_ninety_in_order_never_more_than_twenty_handed():
    conn = connect()
    agent = "a"
    for i in range(1, 991):
        put(conn, agent, i)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    handed_out = []
    t = 1000.0
    while True:
        ids = l.due(conn, agent, gen, t)
        if not ids:
            break
        batch = l.hand_over(conn, agent, gen, t, ids)
        handed_out.extend(b["message_id"] for b in batch)
        n = conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                         (agent, HANDED)).fetchone()[0]
        assert n <= 20
        for b in batch:
            l.report(conn, agent, gen, b["message_id"], b["attempt"], "handled", t)
        t += 1.0
    assert handed_out == list(range(1, 991))


# ---------------------------------------------------------------------------
# 201 waiting rows: 400 too_many, count 201; 200 rows work; start_after
# ---------------------------------------------------------------------------

def test_two_hundred_one_refuses_two_hundred_work():
    conn = connect()
    agent = "a"
    for i in range(1, 202):
        put(conn, agent, i)
    with pytest.raises(l.LinkRefused) as err:
        l.claim(conn, agent, "p", 1000.0)
    assert (err.value.status, err.value.code, err.value.count) == (400, "too_many", 201)
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                        (agent, WAITING)).fetchone()[0] == 201
    assert conn.execute("SELECT COUNT(*) FROM a2a_link WHERE agent_id = ?", (agent,)).fetchone()[0] == 0

    for i in range(1, 201):
        put(conn, "b", i)
    r = l.claim(conn, "b", "p", 1000.0)
    assert r["unfinished"] == 200
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                        ("b", WAITING)).fetchone()[0] == 200


def test_start_after_turns_older_into_history():
    conn = connect()
    agent = "a"
    for i in range(1, 251):
        put(conn, agent, i)
    r = l.claim(conn, agent, "p", 1000.0, start_after=50)
    assert r["unfinished"] == 200
    rows = conn.execute("SELECT message_id, state FROM a2a_delivery WHERE agent_id = ? ORDER BY message_id",
                        (agent,)).fetchall()
    assert [m for m, _ in rows[:50]] == list(range(1, 51))
    assert all(s == HISTORY for _, s in rows[:50])
    assert all(s == WAITING for _, s in rows[50:])


# ---------------------------------------------------------------------------
# every retry step, then failed; a later message is handed out meanwhile
# ---------------------------------------------------------------------------

def test_every_retry_step_then_failed():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    assert [b["message_id"] for b in l.hand_over(conn, agent, gen, 1000.0, [1])] == [1]
    assert l.due(conn, agent, gen, 1030.0) == [1]          # failure 1, next_try_at 1030
    l.hand_over(conn, agent, gen, 1030.0, [1])              # again at once: attempt 2, next_try_at 1060
    assert l.due(conn, agent, gen, 1060.0) == []            # failure 2, next_try_at 1090
    put(conn, agent, 2)                                     # later message
    assert l.due(conn, agent, gen, 1075.0) == [2]           # handed out meanwhile
    l.hand_over(conn, agent, gen, 1075.0, [2])
    l.report(conn, agent, gen, 2, 1, "handled", 1075.0)     # 2 is done, out of the way
    assert l.due(conn, agent, gen, 1090.0) == [1]           # due again
    l.hand_over(conn, agent, gen, 1090.0, [1])              # attempt 3, next_try_at 1120
    assert l.due(conn, agent, gen, 1120.0) == []            # failure 3, next_try_at 1240
    assert l.due(conn, agent, gen, 1240.0) == [1]           # due again
    l.hand_over(conn, agent, gen, 1240.0, [1])              # attempt 4, next_try_at 1270
    assert l.due(conn, agent, gen, 1270.0) == []            # failure 4, next_try_at 1870
    assert l.due(conn, agent, gen, 1870.0) == [1]           # due again
    l.hand_over(conn, agent, gen, 1870.0, [1])              # attempt 5, next_try_at 1900
    assert l.due(conn, agent, gen, 1900.0) == []            # failure 5 -> failed
    state, nxt = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                              (agent,)).fetchone()
    assert (state, nxt) == (FAILED, None)
    assert conn.execute("SELECT failures FROM a2a_retry WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == 5


# ---------------------------------------------------------------------------
# six claims with a hand-over between them
# ---------------------------------------------------------------------------

def test_six_claims_with_handovers():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    t = 1000.0
    gen = l.claim(conn, agent, "p", t)["generation"]
    batch = l.hand_over(conn, agent, gen, t, [1])
    assert batch[0]["possible_repeat"] is False     # fresh message
    for _ in range(4):
        t += 1.0
        gen = l.claim(conn, agent, "p", t)["generation"]
        batch = l.hand_over(conn, agent, gen, t, [1])
        assert batch[0]["possible_repeat"] is True
    # attempt is 5 now; the 6th claim delays the message by 120 s
    t += 1.0
    gen = l.claim(conn, agent, "p", t)["generation"]
    assert l.hand_over(conn, agent, gen, t, [1]) == []
    assert l.due(conn, agent, gen, t) == []
    assert l.due(conn, agent, gen, t + 120.0) == [1]
    batch = l.hand_over(conn, agent, gen, t + 120.0, [1])
    assert batch[0]["possible_repeat"] is True
    assert batch[0]["attempt"] == 6


# ---------------------------------------------------------------------------
# message X handed out and never confirmed over 5 claims
# ---------------------------------------------------------------------------

def test_unconfirmed_over_five_claims():
    conn = connect()
    agent = "a"
    put(conn, agent, 9)
    put(conn, agent, 10)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    for i in range(5):
        gen = l.claim(conn, agent, "p", 1000.0 + i)["generation"]
        assert l.hand_over(conn, agent, gen, 1000.0 + i, [9])[0]["message_id"] == 9
    gen = l.claim(conn, agent, "p", 1005.0)["generation"]
    assert l.due(conn, agent, gen, 1005.0) == [10]
    assert l.due(conn, agent, gen, 1124.0) == [10]
    assert l.due(conn, agent, gen, 1125.0) == [9, 10]


# ---------------------------------------------------------------------------
# a row fails with an error text; it survives a claim
# ---------------------------------------------------------------------------

def test_failure_keeps_error_after_claim():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    for i, t in enumerate((1000.0, 1000.0, 1030.0, 1150.0, 1750.0), start=1):
        batch = l.hand_over(conn, agent, gen, t, [1])
        assert batch[0]["attempt"] == i, batch
        l.report(conn, agent, gen, 1, i, "attempt_failed", t, error="boom " * 100)
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == FAILED
    row = conn.execute("SELECT failures, last_error FROM a2a_retry WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()
    assert (row[0], row[1]) == (5, ("boom " * 100)[:500])
    gen = l.claim(conn, agent, "p", 2000.0)["generation"]
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == FAILED
    row = conn.execute("SELECT failures, last_error FROM a2a_retry WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()
    assert (row[0], row[1]) == (5, ("boom " * 100)[:500])


# ---------------------------------------------------------------------------
# readable limits the claim
# ---------------------------------------------------------------------------

def test_readable_limits_claim():
    conn = connect()
    for i in range(1, 251):
        put(conn, "a", i)
        put(conn, "b", i)
    r = l.claim(conn, "a", "p", 1000.0, readable=set(range(1, 11)))
    assert r["unfinished"] == 10
    with pytest.raises(l.LinkRefused) as err:
        l.claim(conn, "b", "p", 1000.0, readable=set(range(1, 202)))
    assert (err.value.status, err.value.code, err.value.count) == (400, "too_many", 201)
    assert conn.execute("SELECT COUNT(*) FROM a2a_link WHERE agent_id = ?", ("b",)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                        ("b", WAITING)).fetchone()[0] == 250


# ---------------------------------------------------------------------------
# an id in both readable and unreadable is not handed out
# ---------------------------------------------------------------------------

def test_id_in_both_is_unreadable():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    put(conn, agent, 2)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    out = l.hand_over(conn, agent, gen, 1000.0, [2], [1])
    assert [b["message_id"] for b in out] == [2]
    state, nxt = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                              (agent,)).fetchone()
    assert (state, nxt) == (WAITING, 1060.0)
    assert l.due(conn, agent, gen, 1000.0) == []
    gen = l.claim(conn, agent, "p", 1001.0)["generation"]
    l.hand_over(conn, agent, gen, 1001.0, [2])          # 2 handed until 1031
    gen = l.claim(conn, agent, "p", 1031.0)["generation"]
    l.hand_over(conn, agent, gen, 1031.0, [2])          # 2 handed until 1061
    assert l.due(conn, agent, gen, 1060.0) == [1]


# ---------------------------------------------------------------------------
# late report of attempt 1 after attempt 2 was handed out
# ---------------------------------------------------------------------------

def test_late_report_old_attempt():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    gen = l.claim(conn, agent, "p", 1001.0)["generation"]
    l.hand_over(conn, agent, gen, 1001.0, [1])
    with pytest.raises(l.LinkRefused) as err:
        l.report(conn, agent, gen, 1, 1, "handled", 1002.0)
    assert (err.value.status, err.value.code) == (409, "old_attempt")
    state, attempt = conn.execute("SELECT state, attempt FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                                  (agent,)).fetchone()
    assert (state, attempt) == (HANDED, 2)


# ---------------------------------------------------------------------------
# in_session for attempt 1 after its time ran out but before attempt 2
# ---------------------------------------------------------------------------

def test_in_session_after_timeout_before_retry():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    assert l.report(conn, agent, gen, 1, 1, "in_session", 1040.0) == "in_session"
    state, at = conn.execute("SELECT state, in_session_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                             (agent,)).fetchone()
    assert (state, at) == (IN_SESSION, 1040.0)


# ---------------------------------------------------------------------------
# queued stops the clock; a new claim puts the row back
# ---------------------------------------------------------------------------

def test_queued_stops_the_clock():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    l.report(conn, agent, gen, 1, 1, "queued", 1000.0)
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == HANDED
    assert l.due(conn, agent, gen, 3600.0) == []
    gen = l.claim(conn, agent, "p", 3600.0)["generation"]
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == WAITING


# ---------------------------------------------------------------------------
# busy heartbeats every 15 s for 10 minutes
# ---------------------------------------------------------------------------

def test_busy_heartbeats_preserve_hand_over():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    l.heartbeat(conn, agent, gen, True, 1000.0)
    for i in range(1, 41):
        l.heartbeat(conn, agent, gen, True, 1000.0 + 15.0 * i)
    for t in (1015.0, 1030.0, 1600.0):
        assert l.due(conn, agent, gen, t) == []
    assert l.due(conn, agent, gen, 1645.0) == [1]


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------

def test_placement_rules():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    assert l.claim(conn, agent, "p1", 1000.0)["generation"] == 1000
    assert l.claim(conn, agent, "p1", 1001.0)["generation"] == 1001
    for bad in ("", "x" * 201, "a\x00b"):
        with pytest.raises(l.LinkRefused) as err:
            l.claim(conn, agent, bad, 1005.0)
        assert (err.value.status, err.value.code) == (400, "bad_placement")
    with pytest.raises(l.LinkRefused) as err:
        l.claim(conn, agent, "p2", 1002.0)
    assert (err.value.status, err.value.code) == (409, "other_placement")
    assert l.claim(conn, agent, "p2", 1002.0, takeover=True)["generation"] == 1002
    for kwargs in ({}, {"takeover": True}):
        with pytest.raises(l.LinkRefused) as err:
            l.claim(conn, agent, "p1", 1003.0, **kwargs)
        assert (err.value.status, err.value.code) == (409, "placement_replaced")
    for fn, args in ((l.heartbeat, (conn, agent, 1001, False, 2000.0)),
                     (l.hand_over, (conn, agent, 1001, 2000.0, [])),
                     (l.report, (conn, agent, 1001, 1, 1, "handled", 2000.0))):
        with pytest.raises(l.LinkRefused) as err:
            fn(*args)
        assert (err.value.status, err.value.code) == (409, "old_generation")


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

def test_generation_rules():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    assert l.claim(conn, agent, "p", 1000.0)["generation"] == 1000
    assert l.claim(conn, agent, "p", 1000.0)["generation"] == 1001
    assert l.claim(conn, agent, "p", 500.0)["generation"] == 1002
    assert l.claim(conn, agent, "p", 5000.0)["generation"] == 5000


# ---------------------------------------------------------------------------
# agent A cannot change or see a row of agent B
# ---------------------------------------------------------------------------

def test_agent_isolation():
    conn = connect()
    put(conn, "a", 1)
    put(conn, "b", 2)
    gen = l.claim(conn, "a", "p", 1000.0)["generation"]
    with pytest.raises(l.LinkRefused) as err:
        l.report(conn, "a", gen, 2, 0, "handled", 2000.0)
    assert err.value.code == "no_row"
    l.hand_over(conn, "a", gen, 1000.0, [1])
    l.report(conn, "a", gen, 1, 1, "handled", 1000.0)
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 2", ("b",)).fetchone()[0] == WAITING
    assert l.hand_over(conn, "a", gen, 1000.0, [2]) == []
    assert l.unfinished(conn, "a") == 0


# ---------------------------------------------------------------------------
# an unreadable message
# ---------------------------------------------------------------------------

def test_unreadable_message():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    put(conn, agent, 2)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    assert [b["message_id"] for b in l.hand_over(conn, agent, gen, 1000.0, [2], [1])] == [2]
    assert l.unfinished(conn, agent) == 1
    assert l.due(conn, agent, gen, 1000.0) == []
    gen = l.claim(conn, agent, "p", 1031.0)["generation"]
    l.hand_over(conn, agent, gen, 1031.0, [2])      # 2 handed until 1061
    assert l.due(conn, agent, gen, 1059.0) == []
    assert l.due(conn, agent, gen, 1060.0) == [1]
    l.report(conn, agent, gen, 2, 2, "handled", 1060.0)
    l.hand_over(conn, agent, gen, 1060.0, [], [1])
    late = 1000.0 + 7 * 86400 + 1
    l.hand_over(conn, agent, gen, late, [], [1])   # still unreadable after 7 days -> failed
    assert l.due(conn, agent, gen, late) == []
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == FAILED


# ---------------------------------------------------------------------------
# 30 unreadable in front: the 20 behind come out in the same hand_over call
# ---------------------------------------------------------------------------

def test_thirty_unreadable_twenty_behind():
    conn = connect()
    agent = "a"
    for i in range(1, 31):
        put(conn, agent, i)
    for i in range(31, 51):
        put(conn, agent, i)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    out = l.hand_over(conn, agent, gen, 1000.0, list(range(31, 51)), list(range(1, 31)))
    assert [b["message_id"] for b in out] == list(range(31, 51))
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                        (agent, HANDED)).fetchone()[0] == 20


# ---------------------------------------------------------------------------
# report for a waiting row never handed out gives 404 no_row
# ---------------------------------------------------------------------------

def test_report_never_handed_is_no_row():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    for mid in (1, 999):
        with pytest.raises(l.LinkRefused) as err:
            l.report(conn, agent, gen, mid, 0, "handled", 2000.0)
        assert err.value.code == "no_row"


# ---------------------------------------------------------------------------
# failed -> in_session and failed -> handled; handled -> in_session changes nothing
# ---------------------------------------------------------------------------

def test_failed_transitions():
    conn = connect()
    agent = "a"
    put(conn, agent, 1, state=FAILED, attempt=1)
    put(conn, agent, 2, state=FAILED, attempt=1)
    put(conn, agent, 3, state=HANDLED, attempt=1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    assert l.report(conn, agent, gen, 1, 1, "in_session", 1000.0) == "in_session"
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == IN_SESSION
    assert l.report(conn, agent, gen, 2, 1, "handled", 1000.0) == "handled"
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 2", (agent,)).fetchone()[0] == HANDLED
    assert l.report(conn, agent, gen, 3, 1, "in_session", 1000.0) == "handled"
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 3", (agent,)).fetchone()[0] == HANDLED


# ---------------------------------------------------------------------------
# a row acknowledged between due and hand_over is skipped
# ---------------------------------------------------------------------------

def test_acked_between_due_and_hand_over():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    gen = l.claim(conn, agent, "p", 1001.0)["generation"]
    assert l.due(conn, agent, gen, 1001.0) == [1]
    d.mark_handled(conn, "a", 1, 1001.5)
    assert l.hand_over(conn, agent, gen, 1002.0, [1]) == []
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()[0] == HANDLED


# ---------------------------------------------------------------------------
# repeated reports and backward reports change nothing
# ---------------------------------------------------------------------------

def test_repeated_and_backward_reports_change_nothing():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    l.hand_over(conn, agent, gen, 1000.0, [1])
    l.report(conn, agent, gen, 1, 1, "handled", 1000.0)
    l.report(conn, agent, gen, 1, 1, "handled", 1000.0)
    assert l.report(conn, agent, gen, 1, 1, "queued", 1000.0) == "handled"
    state, attempt, handled_at = conn.execute(
        "SELECT state, attempt, handled_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 1", (agent,)).fetchone()
    assert (state, attempt, handled_at) == (HANDLED, 1, 1000.0)


# ---------------------------------------------------------------------------
# one test without row_factory: columns are read by position
# ---------------------------------------------------------------------------

def test_works_without_row_factory():
    conn = sqlite3.connect(":memory:")
    conn.executescript(d.SCHEMA + l.SCHEMA)
    put(conn, "a", 1)
    gen = l.claim(conn, "a", "p", 1000.0)["generation"]
    out = l.hand_over(conn, "a", gen, 1000.0, [1])
    assert out[0]["message_id"] == 1
    assert out[0]["attempt"] == 1
    assert out[0]["possible_repeat"] is False
    assert out[0]["generation"] == gen
    assert l.unfinished(conn, "a") == 1


# ---------------------------------------------------------------------------
# claim counts the readable set once, so a generator works
# ---------------------------------------------------------------------------

def test_claim_readable_generator_is_read_once():
    conn = connect()
    put(conn, "a", 1)
    put(conn, "a", 2)
    r = l.claim(conn, "a", "p", 1000.0, readable=(i for i in [1]))
    assert r["unfinished"] == 1


# ---------------------------------------------------------------------------
# a message whose time ran out and was counted by due is in_session
# ---------------------------------------------------------------------------

def test_in_session_after_due_counts_its_attempt():
    conn = connect()
    put(conn, "a", 1)
    gen = l.claim(conn, "a", "p", 1000.0)["generation"]
    l.hand_over(conn, "a", gen, 1000.0, [1])
    assert l.due(conn, "a", gen, 1060.0) == [1]
    assert l.report(conn, "a", gen, 1, 1, "in_session", 1060.0) == "in_session"
    state = conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                        ("a",)).fetchone()[0]
    assert state == IN_SESSION
    assert l.due(conn, "a", gen, 1060.0) == []
    gen2 = l.claim(conn, "a", "p", 1100.0)["generation"]
    assert l.due(conn, "a", gen2, 1100.0) == []
    assert l.hand_over(conn, "a", gen2, 1100.0, [1]) == []
    assert l.report(conn, "a", gen2, 1, 1, "in_session", 1100.0) == "in_session"


# ---------------------------------------------------------------------------
# every refusal leaves the database unchanged
# ---------------------------------------------------------------------------

def test_refusals_change_nothing():
    conn = connect()
    put(conn, "a", 1)
    put(conn, "a", 2)
    put(conn, "b", 3)
    before = list(conn.iterdump())

    def refused(call):
        with pytest.raises(l.LinkRefused):
            call()
        assert list(conn.iterdump()) == before

    refused(lambda: l.claim(conn, "a", "", 1000.0))
    refused(lambda: l.claim(conn, "a", "x" * 201, 1000.0))
    refused(lambda: l.claim(conn, "a", "a\x00b", 1000.0))

    l.claim(conn, "a", "p1", 1000.0)

    # another placement without takeover: other_placement
    before = list(conn.iterdump())
    refused(lambda: l.claim(conn, "a", "p2", 1001.0))

    # take the p1 link over and then try p1 again: placement_replaced
    l.claim(conn, "a", "p2", 1002.0, takeover=True)
    before = list(conn.iterdump())
    refused(lambda: l.claim(conn, "a", "p1", 1003.0))
    refused(lambda: l.claim(conn, "a", "p1", 1004.0, takeover=True))

    # 201 waiting on c: too_many with and without start_after
    for i in range(1, 202):
        put(conn, "c", i)
    before = list(conn.iterdump())
    refused(lambda: l.claim(conn, "c", "p2", 2000.0))
    refused(lambda: l.claim(conn, "c", "p2", 2001.0, start_after=0))

    for i in range(1, 251):
        put(conn, "d", i)
    before = list(conn.iterdump())
    refused(lambda: l.claim(conn, "d", "p2", 3000.0, start_after=0))
    assert list(conn.iterdump()) == before


# ---------------------------------------------------------------------------
# 20 handed out as queued: due reports nothing although rows are waiting
# ---------------------------------------------------------------------------

def test_twenty_queued_leaves_due_empty():
    conn = connect()
    agent = "a"
    # 30 waiting: the first 20 get handed out and reported queued, the rest stay waiting
    for i in range(1, 31):
        put(conn, agent, i)
    gen = l.claim(conn, agent, "p", 1000.0, allow_many=True)["generation"]
    for mid in range(1, 21):
        l.hand_over(conn, agent, gen, 1000.0, [mid])
        l.report(conn, agent, gen, mid, 1, "queued", 1000.0)
    assert l.due(conn, agent, gen, 1000.0) == []
    # the 20 reported queued are still handed, just not due
    handed = conn.execute("SELECT COUNT(*), SUM(next_try_at IS NULL) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                         (agent, HANDED)).fetchone()
    assert handed == (20, 20)
    # the other 10 are still waiting: due is empty only because 20 are handed
    # (MAX_OPEN), not because the queued rows were lost
    waiting = conn.execute("SELECT message_id FROM a2a_delivery WHERE agent_id = ? AND state = ? ORDER BY message_id",
                          (agent, WAITING)).fetchall()
    assert [m for (m,) in waiting] == list(range(21, 31))
    assert l.due(conn, agent, gen, 1000.0) == []


# ---------------------------------------------------------------------------
# the same id twice in readable is handed out once
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# hand_over reports possible_repeat true but must not lose the a2a_retry row
# it is about to clean up: the next claim must still see the repeat state.
# ---------------------------------------------------------------------------

def test_hand_over_keeps_the_retry_row_for_a_possible_repeat():
    conn = connect()
    put(conn, "a", 1, WAITING, attempt=2, possible_repeat=1)
    conn.execute("INSERT INTO a2a_retry (agent_id, message_id, failures, no_access_since, last_error) "
                 "VALUES ('a', 1, 0, NULL, NULL)")
    gen = l.claim(conn, "a", "p", 1000.0)["generation"]
    out = l.hand_over(conn, "a", gen, 1000.0, [1])
    assert len(out) == 1
    assert out[0]["possible_repeat"] is True
    retry = conn.execute("SELECT failures, no_access_since, last_error FROM a2a_retry "
                        "WHERE agent_id = 'a' AND message_id = 1").fetchone()
    assert retry == (0, None, None)
    # a following claim still sees the row as a repeat; it was not deleted by hand_over
    l.claim(conn, "a", "p", 2000.0)
    row = conn.execute("SELECT possible_repeat FROM a2a_delivery WHERE agent_id = 'a' AND message_id = 1",
                      ()).fetchone()
    assert row[0] == 1


def test_duplicate_id_in_readable_is_handed_once():
    conn = connect()
    put(conn, "a", 1)
    gen = l.claim(conn, "a", "p", 1000.0)["generation"]
    out = l.hand_over(conn, "a", gen, 1000.0, [1, 1])
    assert [b["message_id"] for b in out] == [1]
    assert conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND message_id = 1 AND state = ?",
                       ("a", HANDED)).fetchone()[0] == 1


# ---------------------------------------------------------------------------
# unreadable for 6 days, then readable and handed, then unreadable again:
# the 7 days start again
# ---------------------------------------------------------------------------

def test_unreadable_window_restarts_after_handover():
    conn = connect()
    agent = "a"
    put(conn, agent, 1)
    gen = l.claim(conn, agent, "p", 1000.0)["generation"]
    late = 1000.0 + 6 * 86400
    l.hand_over(conn, agent, gen, late, [], [1])
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                        (agent,)).fetchone()[0] == WAITING
    gen = l.claim(conn, agent, "p", late + 1)["generation"]
    out = l.hand_over(conn, agent, gen, late + 1 + 120, [1])
    assert [b["message_id"] for b in out] == [1]
    later = late + 6 * 86400 + 2
    gen = l.claim(conn, agent, "p", later)["generation"]
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                        (agent,)).fetchone()[0] == WAITING
    l.hand_over(conn, agent, gen, later, [], [1])
    assert conn.execute("SELECT state FROM a2a_delivery WHERE agent_id = ? AND message_id = 1",
                        (agent,)).fetchone()[0] == WAITING


# ---------------------------------------------------------------------------
# agent A's claim, heartbeat and due leave agent B's handed row alone
# ---------------------------------------------------------------------------

def test_does_not_touch_other_agents_row():
    conn = connect()
    put(conn, "a", 1)
    put(conn, "b", 2)
    gen_b = l.claim(conn, "b", "p", 1000.0)["generation"]
    l.hand_over(conn, "b", gen_b, 1000.0, [2])
    row = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 2",
                       ("b",)).fetchone()
    gen_a = l.claim(conn, "a", "p", 2000.0)["generation"]
    l.heartbeat(conn, "a", gen_a, True, 2000.0)
    l.due(conn, "a", gen_a, 2000.0)
    now = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 2",
                       ("b",)).fetchone()
    assert now == row


# ---------------------------------------------------------------------------
# claim, hand_over and report work with a connection that returns Row objects
# ---------------------------------------------------------------------------

@pytest.fixture(params=[None, sqlite3.Row])
def row_conn(request):
    return connect(row_factory=request.param)


def test_claim_hand_over_report_with_row_factory(row_conn):
    conn = row_conn
    put(conn, "a", 1)
    put(conn, "a", 2)
    r = l.claim(conn, "a", "p", 1000.0, allow_many=True)
    assert r["unfinished"] == 2
    assert r["generation"] == 1000
    out = l.hand_over(conn, "a", r["generation"], 1000.0, [1, 2])
    assert [b["message_id"] for b in out] == [1, 2]
    assert out[0]["possible_repeat"] is False
    assert l.report(conn, "a", r["generation"], 1, 1, "handled", 1000.0) == "handled"
    assert l.due(conn, "a", r["generation"], 1000.0) == []
    state, nxt = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = 2",
                             ("a",)).fetchone()
    assert (state, nxt) == (HANDED, 1030.0)
