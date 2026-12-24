"""The store side of an agent's link: claim, hand over, report and retry.

Every bus message gets one row per agent it is for, in the table ``a2a_delivery``
(state ``waiting``). Nothing hands these rows out yet. This module builds the
part that works on the tables only: claiming a link for an agent and placement,
handing out due messages, reporting what happened to them, and retrying the ones
that fail.

Nothing here is called by any route yet. A later PR adds the HTTP routes, the
token check and the rule who may read what, and calls these functions.

The functions work on a sqlite connection and never commit or begin; the caller
owns the transaction. ``now`` is always an argument (seconds, float); this
module never calls ``time.time()``. Only the standard library is used.
"""

from __future__ import annotations

from .a2a_delivery import FAILED, HANDED, HANDLED, HISTORY, IN_SESSION, WAITING, mark_handled

CONFIRM_SECONDS = 30
HEARTBEAT_SECONDS = 15
BUSY_SECONDS = 45
MAX_OPEN = 20
PAUSE_AFTER_ATTEMPTS = 5
MAX_FIRST = 200
NO_ACCESS_RECHECK = 60
NO_ACCESS_SECONDS = 7 * 86400
REPEAT_PAUSE_SECONDS = 120
MAX_FAILURES = 5
RETRY_AFTER = (0, 30, 120, 600)

_STATE_NAMES = {WAITING: "waiting", HANDED: "handed", IN_SESSION: "in_session", HANDLED: "handled", FAILED: "failed"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS a2a_link (
    agent_id TEXT PRIMARY KEY,
    generation INTEGER NOT NULL,
    placement TEXT NOT NULL,
    claimed_at REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    busy INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS a2a_link_replaced (
    agent_id TEXT,
    placement TEXT,
    PRIMARY KEY (agent_id, placement)
);
CREATE TABLE IF NOT EXISTS a2a_retry (
    agent_id TEXT,
    message_id INTEGER,
    failures INTEGER NOT NULL DEFAULT 0,
    no_access_since REAL,
    last_error TEXT,
    PRIMARY KEY (agent_id, message_id)
);
"""


class LinkRefused(Exception):
    """The link cannot be taken or used; nothing was written.

    ``status`` is the HTTP status, ``code`` the refusal code and ``count`` an
    optional accompanying number (for ``too_many``).
    """

    def __init__(self, status: int, code: str, count: int | None = None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.count = count


# ---------------------------------------------------------------------------
# 1. claim
# ---------------------------------------------------------------------------

def claim(conn, agent_id: str, placement: str, now: float, *, takeover: bool = False,
          start_after: int | None = None, allow_many: bool = False,
          readable=None) -> dict:
    """Take (or retake) the link for ``agent_id`` and ``placement``.

    Returns ``{"generation", "unfinished", "heartbeat_s", "confirm_s"}``.
    Every refusal is raised before the function writes anything.
    """
    if not isinstance(placement, str) or not 1 <= len(placement) <= 200 or not placement.isprintable():
        raise LinkRefused(400, "bad_placement")
    if conn.execute("SELECT 1 FROM a2a_link_replaced WHERE agent_id = ? AND placement = ?",
                    (agent_id, placement)).fetchone() is not None:
        raise LinkRefused(409, "placement_replaced")
    row = conn.execute("SELECT generation, placement FROM a2a_link WHERE agent_id = ?", (agent_id,)).fetchone()
    first = row is None
    if not first:
        old_generation, old_placement = row
        if old_placement != placement:
            if not takeover:
                raise LinkRefused(409, "other_placement")
            conn.execute("INSERT OR IGNORE INTO a2a_link_replaced (agent_id, placement) VALUES (?, ?)",
                         (agent_id, old_placement))
    readable_set = None if readable is None else set(readable)
    if first:
        waiting = [r[0] for r in conn.execute(
            "SELECT message_id FROM a2a_delivery WHERE agent_id = ? AND state = ?", (agent_id, WAITING))]
        left = [mid for mid in waiting
                if (start_after is None or mid > start_after)
                and (readable_set is None or mid in readable_set)]
        if len(left) > MAX_FIRST and not allow_many:
            raise LinkRefused(400, "too_many", count=len(left))
        if start_after is not None:
            conn.execute("UPDATE a2a_delivery SET state = ? WHERE agent_id = ? AND state = ? AND message_id <= ?",
                         (HISTORY, agent_id, WAITING, start_after))
        generation = int(now)
    else:
        generation = max(old_generation + 1, int(now))
    pause = now + REPEAT_PAUSE_SECONDS
    conn.execute("""UPDATE a2a_delivery SET state = ?, possible_repeat = 1,
        next_try_at = CASE WHEN attempt < ? THEN NULL ELSE ? END
        WHERE agent_id = ? AND state = ?""",
                 (WAITING, PAUSE_AFTER_ATTEMPTS, pause, agent_id, HANDED))
    conn.execute("""DELETE FROM a2a_retry WHERE agent_id = ? AND (
        NOT EXISTS (SELECT 1 FROM a2a_delivery d
                    WHERE d.agent_id = a2a_retry.agent_id AND d.message_id = a2a_retry.message_id)
        OR EXISTS (SELECT 1 FROM a2a_delivery d
                   WHERE d.agent_id = a2a_retry.agent_id AND d.message_id = a2a_retry.message_id
                     AND d.state IN (?, ?, ?)))""",
                   (agent_id, IN_SESSION, HANDLED, HISTORY))
    conn.execute("""INSERT INTO a2a_link (agent_id, generation, placement, claimed_at, heartbeat_at, busy)
        VALUES (?, ?, ?, ?, ?, 0)
        ON CONFLICT(agent_id) DO UPDATE SET generation = excluded.generation, placement = excluded.placement,
            claimed_at = excluded.claimed_at, heartbeat_at = excluded.heartbeat_at, busy = 0""",
        (agent_id, generation, placement, now, now))
    return {"generation": generation, "unfinished": unfinished(conn, agent_id, readable_set),
            "heartbeat_s": HEARTBEAT_SECONDS, "confirm_s": CONFIRM_SECONDS}


# ---------------------------------------------------------------------------
# 2. check
# ---------------------------------------------------------------------------

def check(conn, agent_id: str, generation: int) -> None:
    """Raise 409 ``old_generation`` unless ``generation`` is the link's."""
    row = conn.execute("SELECT generation FROM a2a_link WHERE agent_id = ?", (agent_id,)).fetchone()
    if row is None or row[0] != generation:
        raise LinkRefused(409, "old_generation")


# ---------------------------------------------------------------------------
# 3. heartbeat
# ---------------------------------------------------------------------------

def heartbeat(conn, agent_id: str, generation: int, busy: bool, now: float) -> None:
    """Write ``heartbeat_at`` and ``busy``.

    With ``busy`` true, every handed row whose ``next_try_at`` is not NULL gets
    ``max(next_try_at, now + BUSY_SECONDS)``. With ``busy`` false no row changes.
    """
    check(conn, agent_id, generation)
    conn.execute("UPDATE a2a_link SET heartbeat_at = ?, busy = ? WHERE agent_id = ?",
                 (now, 1 if busy else 0, agent_id))
    if busy:
        conn.execute("""UPDATE a2a_delivery SET next_try_at = MAX(next_try_at, ?)
            WHERE agent_id = ? AND state = ? AND next_try_at IS NOT NULL""",
                     (now + BUSY_SECONDS, agent_id, HANDED))


# ---------------------------------------------------------------------------
# 4. due
# ---------------------------------------------------------------------------

def _failure(conn, agent_id: str, message_id: int, now: float, set_repeat: bool = True) -> int:
    """Count one more failure in ``a2a_retry`` and step the row on.

    Returns the new state of the row: WAITING (failures 1 to 4) or FAILED
    (failure 5).
    """
    row = conn.execute("SELECT failures FROM a2a_retry WHERE agent_id = ? AND message_id = ?",
                       (agent_id, message_id)).fetchone()
    failures = (row[0] if row is not None else 0) + 1
    conn.execute("""INSERT INTO a2a_retry (agent_id, message_id, failures) VALUES (?, ?, ?)
        ON CONFLICT(agent_id, message_id) DO UPDATE SET failures = excluded.failures""",
                 (agent_id, message_id, failures))
    if failures < MAX_FAILURES:
        if set_repeat:
            conn.execute("UPDATE a2a_delivery SET state = ?, possible_repeat = 1, next_try_at = ? "
                         "WHERE agent_id = ? AND message_id = ?",
                         (WAITING, now + RETRY_AFTER[failures - 1], agent_id, message_id))
        else:
            conn.execute("UPDATE a2a_delivery SET state = ?, next_try_at = ? "
                         "WHERE agent_id = ? AND message_id = ?",
                         (WAITING, now + RETRY_AFTER[failures - 1], agent_id, message_id))
        return WAITING
    if set_repeat:
        conn.execute("UPDATE a2a_delivery SET state = ?, possible_repeat = 1, next_try_at = NULL "
                     "WHERE agent_id = ? AND message_id = ?",
                     (FAILED, agent_id, message_id))
    else:
        conn.execute("UPDATE a2a_delivery SET state = ?, next_try_at = NULL "
                     "WHERE agent_id = ? AND message_id = ?",
                     (FAILED, agent_id, message_id))
    return FAILED


def _mark_unreadable(conn, agent_id: str, message_id: int, now: float) -> None:
    """Defer a waiting row because the agent cannot read it right now."""
    row = conn.execute("SELECT state, next_try_at FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                       (agent_id, message_id)).fetchone()
    if row is None or row[0] != WAITING:
        return
    if row[1] is not None and row[1] > now:
        return
    cur = conn.execute("SELECT no_access_since FROM a2a_retry WHERE agent_id = ? AND message_id = ?",
                       (agent_id, message_id)).fetchone()
    nas = now if cur is None or cur[0] is None else cur[0]
    if now - nas > NO_ACCESS_SECONDS:
        conn.execute("UPDATE a2a_delivery SET state = ?, next_try_at = NULL WHERE agent_id = ? AND message_id = ?",
                     (FAILED, agent_id, message_id))
    else:
        conn.execute("UPDATE a2a_delivery SET next_try_at = ? WHERE agent_id = ? AND message_id = ? AND state = ?",
                     (now + NO_ACCESS_RECHECK, agent_id, message_id, WAITING))
    conn.execute("""INSERT INTO a2a_retry (agent_id, message_id, failures, no_access_since, last_error)
        VALUES (?, ?, 0, ?, NULL)
        ON CONFLICT(agent_id, message_id) DO UPDATE SET no_access_since = excluded.no_access_since""",
                 (agent_id, message_id, nas))


def due(conn, agent_id: str, generation: int, now: float, limit: int = 200) -> list[int]:
    """Message ids that could be handed out now.

    This writes: each handed row whose hand-over is lost counts as a failure, so
    the caller runs it in its own short write transaction even though it looks
    like a read. The caller checks the right to read outside the transaction and
    then calls :func:`hand_over`.
    """
    check(conn, agent_id, generation)
    for (mid, nxt) in conn.execute("SELECT message_id, next_try_at FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                                   (agent_id, HANDED)).fetchall():
        if nxt is not None and nxt <= now:
            _failure(conn, agent_id, mid, now)
    handed = conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                          (agent_id, HANDED)).fetchone()[0]
    if handed >= MAX_OPEN:
        return []
    return [r[0] for r in conn.execute(
        "SELECT message_id FROM a2a_delivery WHERE agent_id = ? AND state = ? "
        "AND (next_try_at IS NULL OR next_try_at <= ?) ORDER BY message_id LIMIT ?",
        (agent_id, WAITING, now, limit))]


# ---------------------------------------------------------------------------
# 5. hand_over
# ---------------------------------------------------------------------------

def hand_over(conn, agent_id: str, generation: int, now: float, readable, unreadable=()) -> list[dict]:
    """Hand out due messages.

    ``readable`` and ``unreadable`` are collections of message ids from
    :func:`due`; an id in both counts as unreadable. Returns, in order,
    ``{"message_id", "attempt", "possible_repeat", "generation"}``.
    """
    check(conn, agent_id, generation)
    unreadable_ids = set(unreadable)
    for mid in unreadable_ids:
        _mark_unreadable(conn, agent_id, mid, now)
    handed = conn.execute("SELECT COUNT(*) FROM a2a_delivery WHERE agent_id = ? AND state = ?",
                          (agent_id, HANDED)).fetchone()[0]
    out = []
    for mid in sorted(readable):
        if handed >= MAX_OPEN:
            break
        if mid in unreadable_ids:
            continue
        row = conn.execute("SELECT state, attempt, next_try_at, possible_repeat FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                           (agent_id, mid)).fetchone()
        if row is None or row[0] != WAITING or (row[2] is not None and row[2] > now):
            continue
        possible = row[3]
        attempt = row[1] + 1
        conn.execute("""UPDATE a2a_delivery SET state = ?, attempt = ?, generation = ?, handed_at = ?,
            next_try_at = ? WHERE agent_id = ? AND message_id = ? AND state = ?""",
                     (HANDED, attempt, generation, now, now + CONFIRM_SECONDS, agent_id, mid, WAITING))
        # Keep the retry row while the row is handed out: the failures and the
        # no_access state must survive the cleanup below, or the next claim would
        # lose the repeat state this hand_over reports.
        conn.execute("UPDATE a2a_retry SET no_access_since = NULL WHERE agent_id = ? AND message_id = ?",
                     (agent_id, mid))
        conn.execute("""DELETE FROM a2a_retry WHERE agent_id = ? AND message_id = ? AND failures = 0
                     AND last_error IS NULL AND no_access_since IS NULL
                     AND NOT EXISTS (SELECT 1 FROM a2a_delivery d
                                    WHERE d.agent_id = a2a_retry.agent_id AND d.message_id = a2a_retry.message_id
                                      AND d.possible_repeat = 1)""",
                 (agent_id, mid))
        out.append({"message_id": mid, "attempt": attempt,
                    "possible_repeat": bool(possible) if possible is not None else False,
                    "generation": generation})
        handed += 1
    return out


# ---------------------------------------------------------------------------
# 6. report
# ---------------------------------------------------------------------------

def report(conn, agent_id: str, generation: int, message_id: int, attempt: int, state: str,
           now: float, error=None) -> str:
    """Report what happened to a handed-out message.

    Returns the name of the state after the call. Only the changes named for the
    given state happen; anything else changes nothing and is no error.
    """
    check(conn, agent_id, generation)
    if state not in ("queued", "in_session", "handled", "attempt_failed"):
        raise LinkRefused(400, "bad_state")
    row = conn.execute("SELECT state, attempt FROM a2a_delivery WHERE agent_id = ? AND message_id = ?",
                       (agent_id, message_id)).fetchone()
    if row is None or row[0] == HISTORY or row[1] == 0:
        raise LinkRefused(404, "no_row")
    if attempt != row[1]:
        raise LinkRefused(409, "old_attempt")
    current = row[0]
    if state == "queued":
        if current == HANDED:
            conn.execute("UPDATE a2a_delivery SET next_try_at = NULL WHERE agent_id = ? AND message_id = ?",
                         (agent_id, message_id))
    elif state == "in_session":
        if current in (WAITING, HANDED, FAILED):
            conn.execute("UPDATE a2a_delivery SET state = ?, in_session_at = ?, next_try_at = NULL "
                         "WHERE agent_id = ? AND message_id = ?",
                         (IN_SESSION, now, agent_id, message_id))
            current = IN_SESSION
    elif state == "handled":
        mark_handled(conn, agent_id, message_id, now)
        current = HANDLED
    elif state == "attempt_failed":
        if current == HANDED:
            current = _failure(conn, agent_id, message_id, now, set_repeat=False)
            if error is not None:
                conn.execute("UPDATE a2a_retry SET last_error = ? WHERE agent_id = ? AND message_id = ?",
                             (str(error)[:500], agent_id, message_id))
    return _STATE_NAMES[current]


# ---------------------------------------------------------------------------
# 7. unfinished
# ---------------------------------------------------------------------------

def unfinished(conn, agent_id: str, readable=None) -> int:
    """Rows in ``waiting`` or ``handed``.

    With ``readable`` None those with a ``no_access_since`` do not count. With
    ``readable`` exactly those whose id is in it count.
    """
    if readable is None:
        return conn.execute("""SELECT COUNT(*) FROM a2a_delivery d
            LEFT JOIN a2a_retry r ON r.agent_id = d.agent_id AND r.message_id = d.message_id
            WHERE d.agent_id = ? AND d.state IN (?, ?) AND r.no_access_since IS NULL""",
                            (agent_id, WAITING, HANDED)).fetchone()[0]
    want = set(readable)
    rows = conn.execute("SELECT message_id FROM a2a_delivery WHERE agent_id = ? AND state IN (?, ?)",
                        (agent_id, WAITING, HANDED)).fetchall()
    return sum(1 for (mid,) in rows if mid in want)
