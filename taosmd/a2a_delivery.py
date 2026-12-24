"""Delivery rows of the A2A bus: who a message is for, and whether they have it.

taOS sends the bus a signed list of agents and their names (``POST /a2a/names``).
From then on every message that is written gets one row per agent it is for, in the
same transaction as the message. **Without such a list nothing happens here**: no
rows, and every answer of the bus is as before.

The functions work on a sqlite connection and never commit; the caller owns the
transaction (see ``ArchiveStore.record`` and ``ArchiveStore.a2a_transaction``).
Nothing at the top of this module needs the optional crypto packages.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from functools import cached_property

from .mentions import _MENTION_RE, _normalise_handle

WAITING, HANDED, IN_SESSION, HANDLED, FAILED, HISTORY = range(6)

SCHEMA = """
CREATE TABLE IF NOT EXISTS a2a_delivery (
    agent_id TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    state INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    possible_repeat INTEGER NOT NULL DEFAULT 0,
    generation INTEGER,
    next_try_at REAL,
    created_at REAL NOT NULL,
    handed_at REAL,
    in_session_at REAL,
    handled_at REAL,
    PRIMARY KEY (agent_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_a2a_delivery_state ON a2a_delivery(agent_id, state, message_id);

CREATE TABLE IF NOT EXISTS a2a_name (
    name TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_a2a_name_agent ON a2a_name(agent_id);

CREATE TABLE IF NOT EXISTS a2a_unresolved (
    name TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (name, message_id)
);
CREATE INDEX IF NOT EXISTS idx_a2a_unresolved_created ON a2a_unresolved(created_at);

CREATE TABLE IF NOT EXISTS a2a_thread_people (
    thread TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    -- 1: a permanent id. 0: a spelling no list knew yet.
    known INTEGER NOT NULL,
    PRIMARY KEY (thread, agent_id)
);
CREATE TABLE IF NOT EXISTS a2a_answered (
    agent_id TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    PRIMARY KEY (agent_id, message_id)
);
"""

REVISION_KEY = "a2a_names_revision"
SHA_KEY = "a2a_names_sha256"
SEEN_TO_KEY = "a2a_delivery_seen_to"
ROWS_FROM_KEY = "a2a_delivery_rows_from"

# An @name counts when it starts within this many characters of the first line.
ADDRESS_CHARS = 300
MAX_NAME_CHARS = 200
# A name nobody has yet waits this long for a list that knows it.
UNRESOLVED_SECONDS = 24 * 3600

NO_ROW_KINDS = frozenset({"ack", "receipt", "digest"})
# A reply of these kinds says nothing about having dealt with the message.
NOT_AN_ANSWER_KINDS = frozenset({"receipt", "digest"})


# ---------------------------------------------------------------------------
# Small reads
# ---------------------------------------------------------------------------

def _setting(conn, key: str) -> str | None:
    row = conn.execute("SELECT value FROM archive_settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else row[0]


def _set(conn, key: str, value) -> None:
    conn.execute(
        """INSERT INTO archive_settings (key, value) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
        (key, str(value)),
    )


def held_revision(conn) -> int | None:
    """Revision of the name list in use, or None: this bus has no list."""
    value = _setting(conn, REVISION_KEY)
    return None if value is None else int(value)


def _seen_to(conn) -> int:
    return int(_setting(conn, SEEN_TO_KEY) or 0)


def has_gap(conn, before: int | None = None) -> bool:
    """True when there are bus messages (below ``before``) nobody looked at for rows."""
    sql = "SELECT 1 FROM archive_index WHERE event_type = 'a2a' AND id > ?"
    args = [_seen_to(conn)]
    if before is not None:
        sql += " AND id < ?"
        args.append(before)
    return conn.execute(sql + " LIMIT 1", args).fetchone() is not None


def _agent(conn, name) -> str | None:
    """The permanent id behind a name, an @name or the id itself."""
    if not isinstance(name, str):
        return None
    row = conn.execute(
        "SELECT agent_id FROM a2a_name WHERE name = ?", (_normalise_handle(name),)
    ).fetchone()
    return None if row is None else row[0]


def _person(conn, sender: str) -> str:
    """One value per sender. A spelling the list does not know is a person of its own."""
    return _agent(conn, sender) or _normalise_handle(sender)


def _data(text) -> dict:
    try:
        data = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

class Threads:
    """Renamed channels and the channels that are never a talk between two.

    Read from the data dir the first time they are needed, so a bus without a name
    list reads no file for this.
    """

    def __init__(self, data_dir=None):
        self._data_dir = data_dir

    @cached_property
    def _aliases(self) -> dict:
        if self._data_dir is None:
            return {}
        from .admin import A2AAdminState  # noqa: PLC0415

        return A2AAdminState(self._data_dir).channel_aliases()

    @cached_property
    def _broadcast(self) -> frozenset:
        from .config import get_a2a_broadcast_threads  # noqa: PLC0415

        return frozenset(get_a2a_broadcast_threads(self._data_dir))

    def _canonical(self, name: str) -> str:
        seen: set[str] = set()
        while name in self._aliases and name not in seen:
            seen.add(name)
            name = self._aliases[name]
        return name

    def names(self, thread: str) -> list[str]:
        """The present name of ``thread`` and every old name that leads to it."""
        now = self._canonical(thread)
        return [now, *(old for old in self._aliases if old != now and self._canonical(old) == now)]

    def is_broadcast(self, names: list[str]) -> bool:
        return not self._broadcast.isdisjoint(names)

    @cached_property
    def _state(self):
        if self._data_dir is None:
            return None
        from .admin import A2AAdminState  # noqa: PLC0415

        return A2AAdminState(self._data_dir)

    def is_hidden(self, thread: str, message_id: int | None = None) -> bool:
        """True when ``message_id`` is gone or cannot be read from ``thread``.
        Without an id only the channel counts.

        That is a superseded message, or any message of a deleted channel. The old
        name of a renamed channel is not a deleted channel.
        """
        state = self._state
        if state is None:
            return False
        if message_id in state.superseded_messages():
            return True
        if thread not in state.deleted_channels():
            return False
        return thread not in state.channel_aliases()


# ---------------------------------------------------------------------------
# Who a message is for
# ---------------------------------------------------------------------------

@dataclass
class _Mail:
    sender: str
    thread: str
    body: str
    recipient: str | None
    reply_to: object
    kind: str


def _mail(data: dict, sender, thread) -> _Mail | None:
    from .archive import _escape_surrogates  # noqa: PLC0415 - archive imports this module

    body, recipient, kind = data.get("body"), data.get("recipient"), data.get("kind")
    if not isinstance(sender, str) or not sender or not isinstance(thread, str):
        return None
    # Escaped as in the index: sqlite takes no half surrogates. The body is not bound
    # to anything, and an escaped one would move its @names; _addressed() escapes those.
    return _Mail(
        sender=_escape_surrogates(sender), thread=_escape_surrogates(thread),
        body=body if isinstance(body, str) else "",
        recipient=_escape_surrogates(recipient) if isinstance(recipient, str) and recipient else None,
        reply_to=data.get("reply_to"),
        kind=kind if isinstance(kind, str) else "chat",
    )


def _addressed(body: str) -> list[str]:
    """The @names in the address line: the first line that is not empty."""
    from .archive import _escape_surrogates  # noqa: PLC0415 - archive imports this module

    line = next((part for part in body.splitlines() if part.strip()), "")
    found = []
    for match in _MENTION_RE.finditer(line):
        if match.start() >= ADDRESS_CHARS:
            break
        found.append(_escape_surrogates(_normalise_handle(match.group(1))))
    return list(dict.fromkeys(found))


def _author(conn, name: str, threads: list[str]) -> str | None:
    """The agent who wrote a stored message of a thread with these names.

    A permanent id that wrote there stays that agent, also when somebody else has it as
    a name now. It is nobody when that agent left the list.
    """
    marks = ",".join("?" * len(threads))
    row = conn.execute(
        f"""SELECT p.agent_id, EXISTS(SELECT 1 FROM a2a_name n WHERE n.agent_id = p.agent_id)
            FROM a2a_thread_people p
            WHERE p.thread IN ({marks}) AND p.known AND p.agent_id IN (?, ?) LIMIT 1""",
        (*threads, name, _normalise_handle(name)),
    ).fetchone()
    if row is None:
        return _agent(conn, name)
    return row[0] if row[1] else None


def _message_id(value) -> int | None:
    """``reply_to`` as a row id. It is free text on the bus: anything else is no id."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,18}", value):
        return int(value)
    return None


def _decide(conn, mail: _Mail, redacted: _Mail, threads: Threads,
            people: set[str] | None = None) -> tuple[dict, list[str]]:
    """``({agent_id: reason}, [names nobody has])`` for one message."""
    agents: dict[str, str] = {}
    unknown: list[str] = []
    if mail.kind in NO_ROW_KINDS:
        return agents, unknown

    asked = [(name, "address") for name in _addressed(mail.body)]
    if mail.recipient is not None:
        asked.insert(0, (_normalise_handle(mail.recipient), "recipient"))
    # A secret can look like a name (@token). Only what the stored text shows too may
    # be kept or reported as an unknown name.
    shown = None
    for name, reason in asked:
        agent = _agent(conn, name)
        if agent is not None:
            agents.setdefault(agent, reason)
            continue
        if shown is None:
            shown = set(_addressed(redacted.body))
            if redacted.recipient is not None:
                shown.add(_normalise_handle(redacted.recipient))
        if name and name in shown and len(name) <= MAX_NAME_CHARS and name not in unknown:
            unknown.append(name)

    sender = _person(conn, mail.sender)
    if mail.kind != "review":
        names = threads.names(mail.thread)
        marks = ",".join("?" * len(names))
        replied = _message_id(mail.reply_to)
        if replied is not None:
            # Only a message of the same thread: the answer of a send names who it is
            # for, and must not tell who wrote something in a channel the sender may
            # not read.
            row = conn.execute(
                f"""SELECT agent_name, data_json FROM archive_index
                    WHERE id = ? AND event_type = 'a2a' AND app_id IN ({marks})""",
                (replied, *names),
            ).fetchone()
            if row is not None and "admin_action" not in _data(row[1]):
                agent = _author(conn, row[0], names)
                if agent is not None:
                    agents.setdefault(agent, "reply")
        if not threads.is_broadcast(names):
            if people is None:
                people = {r[0] for r in conn.execute(
                    f"SELECT DISTINCT agent_id FROM a2a_thread_people WHERE thread IN ({marks}) LIMIT 3",
                    names,
                )}
            others = people - {sender}
            if len(others) == 1:
                other = others.pop()
                if conn.execute("SELECT 1 FROM a2a_name WHERE agent_id = ? LIMIT 1", (other,)).fetchone():
                    agents.setdefault(other, "one_to_one")
    agents.pop(sender, None)
    return agents, unknown


def _write_rows(conn, message_id: int, ts: float, agents: dict, unknown: list[str]) -> None:
    conn.executemany(
        "INSERT OR IGNORE INTO a2a_delivery (agent_id, message_id, reason, created_at) VALUES (?, ?, ?, ?)",
        [(agent, message_id, reason, ts) for agent, reason in agents.items()],
    )
    if unknown:
        _drop_old_unresolved(conn, time.time())
        conn.executemany(
            "INSERT OR IGNORE INTO a2a_unresolved (name, message_id, created_at) VALUES (?, ?, ?)",
            [(name, message_id, ts) for name in unknown],
        )


def _drop_old_unresolved(conn, now: float) -> None:
    # The upper limit is for a clock that was ahead for a while: those rows would
    # otherwise stay "new" until the clock gets there again.
    conn.execute(
        "DELETE FROM a2a_unresolved WHERE created_at < ? OR created_at > ?",
        (now - UNRESOLVED_SECONDS, now + UNRESOLVED_SECONDS),
    )
    # An answer is only kept while its message still waits for a name.
    conn.execute("DELETE FROM a2a_answered WHERE message_id NOT IN (SELECT message_id FROM a2a_unresolved)")


def _add_person(conn, thread: str, sender: str) -> None:
    agent = _agent(conn, sender)
    _put_person(conn, thread, agent or _normalise_handle(sender), agent is not None)


def _put_person(conn, thread: str, person: str, known: bool) -> None:
    conn.execute(
        """INSERT INTO a2a_thread_people (thread, agent_id, known) VALUES (?, ?, ?)
           ON CONFLICT(thread, agent_id) DO UPDATE SET known = MAX(known, excluded.known)""",
        (thread, person, int(known)),
    )


def fill_gap(conn, threads: Threads, before: int | None = None) -> int:
    """Make the rows of messages that were written without them. Returns how many
    messages were looked at.

    A taOSmd from before the delivery rows writes such messages (after going back a
    version, or beside this one). The names of now count. An ack that is stored with the
    message counts too. A reply among them marks nothing: nobody knows whether its
    sender was verified. Imported messages and admin events are no mail and get no row.
    """
    if held_revision(conn) is None:
        return 0
    rows = conn.execute(
        """SELECT i.id, i.timestamp, i.agent_name, i.app_id, i.data_json,
                  EXISTS(SELECT 1 FROM a2a_import_dedup d WHERE d.row_id = i.id)
           FROM archive_index i
           WHERE i.event_type = 'a2a' AND i.id > ? AND i.id < ? ORDER BY i.id""",
        (_seen_to(conn), before if before is not None else 2**63 - 1),
    ).fetchall()
    for message_id, ts, sender, thread, text, imported in rows:
        data = _data(text)
        mail = None if "admin_action" in data else _mail(data, sender, thread)
        if mail is None:
            continue
        if not imported:
            _write_rows(conn, message_id, ts, *_decide(conn, mail, mail, threads))
            _use_stored_acks(conn, message_id, data, ts)
        _add_person(conn, mail.thread, mail.sender)
    if rows:
        _set(conn, SEEN_TO_KEY, rows[-1][0])
    return len(rows)


def add_old_rows(conn, agent_id: str, start_after: int, threads: Threads) -> int:
    """Rows for one agent from before the first name list.

    A first claim can ask for mail older than the first list: nothing was
    written for those messages. Only people who wrote before a message count
    for one_to_one. Looks at bus messages with ``id <= a2a_delivery_rows_from``
    from the first one on, in id order, in one pass (no admin events, no
    imported line, _mail not None), calls _decide for each message after
    ``start_after`` with the people of its thread so far, and writes a row only
    for ``agent_id`` and only when _decide names it, with its reason and the
    message's own timestamp. An ack of this agent that is stored with the
    message marks the new row handled. Returns how many rows are new. 0 when
    there is no name list or the key is missing. Never touches
    SEEN_TO_KEY, a2a_unresolved, a2a_thread_people or a row that exists.
    """
    if held_revision(conn) is None:
        return 0
    rows_from = _setting(conn, ROWS_FROM_KEY)
    if rows_from is None:
        return 0
    rows_from = int(rows_from)
    rows = conn.execute(
        """SELECT i.id, i.timestamp, i.agent_name, i.app_id, i.data_json,
              EXISTS(SELECT 1 FROM a2a_import_dedup d WHERE d.row_id = i.id)
           FROM archive_index i
           WHERE i.event_type = 'a2a' AND i.id <= ? ORDER BY i.id""",
        (rows_from,),
    ).fetchall()
    new = 0
    writers: dict[str, set[str]] = {}
    thread_names: dict[str, str] = {}
    persons: dict[str, str] = {}
    for message_id, ts, sender, thread, text, imported in rows:
        data = _data(text)
        mail = None if "admin_action" in data else _mail(data, sender, thread)
        if mail is None:
            continue
        thread_key = thread_names.get(thread)
        if thread_key is None:
            names = threads.names(thread)
            if not names:
                continue
            thread_key = names[0]
            thread_names[thread] = thread_key
        people = writers.get(thread_key)
        if people is None:
            people = set()
            writers[thread_key] = people
        if message_id > start_after and not imported:
            agents, _unknown = _decide(conn, mail, mail, threads, people)
            reason = agents.get(agent_id)
            if reason is not None:
                before = conn.total_changes
                _write_rows(conn, message_id, ts, {agent_id: reason}, [])
                if conn.total_changes != before:
                    new += 1
                    acked_by = data.get("acked_by")
                    if isinstance(acked_by, list) and agent_id in acked_by:
                        mark_handled(conn, agent_id, message_id, ts)
        person = persons.get(sender)
        if person is None:
            person = _person(conn, sender)
            persons[sender] = person
        people.add(person)
    return new


def use_acks_without_rows(conn, agent_id: str, now: float) -> int:
    """Mark the agent's waiting, handed or failed rows handled when the message
    has the agent's id in ``acked_by`` (exactly equal, in data_json). An ack
    taken by an older taOSmd is written only on the message, that is why.

    One SELECT with a JOIN. Returns how many rows were marked.
    """
    rows = conn.execute(
        """SELECT d.message_id, i.data_json FROM a2a_delivery d
           JOIN archive_index i ON i.id = d.message_id
           WHERE d.agent_id = ? AND d.state IN (?, ?, ?) AND i.event_type = 'a2a'""",
        (agent_id, WAITING, HANDED, FAILED),
    ).fetchall()
    marked = 0
    for message_id, text in rows:
        acked_by = _data(text).get("acked_by")
        if isinstance(acked_by, list) and agent_id in acked_by:
            marked += mark_handled(conn, agent_id, message_id, now)
    return marked


# ---------------------------------------------------------------------------
# Hooks of ArchiveStore.record()
# ---------------------------------------------------------------------------

class MailHook:
    """Rows for one message sent with ``a2a_send``. ``record()`` calls :meth:`before`
    ahead of the raw line and :meth:`after` behind the index row, in one transaction.

    An error in ``before`` therefore leaves nothing behind. An error in ``after`` rolls
    the index row back; the raw line stays, as after any failure in ``record()``, and a
    later rebuild may index it without rows. The sender got an error and sends again.
    """

    def __init__(self, threads: Threads, *, sender_verified: bool = False, sender_reads: bool = True):
        self._threads = threads
        self._verified = sender_verified
        self._reads = sender_reads
        self._plan: tuple | None = None
        # What the sender is told; stays None on a bus without a name list.
        self.answer: dict | None = None

    def before(self, conn, *, data: dict, redacted, sender, thread, message_id: int) -> None:
        if held_revision(conn) is None:
            return
        fill_gap(conn, self._threads, before=message_id)
        mail = _mail(data, sender, thread)
        if mail is None:
            return
        agents, unknown = _decide(conn, mail, _mail(redacted(), sender, thread), self._threads)
        self._plan = (mail, agents, unknown)

    def after(self, conn, *, message_id: int, ts: float) -> None:
        if self._plan is None:
            return
        mail, agents, unknown = self._plan
        _write_rows(conn, message_id, ts, agents, unknown)
        _add_person(conn, mail.thread, mail.sender)
        replied = _message_id(mail.reply_to)
        if self._verified and replied is not None and mail.kind not in NOT_AN_ANSWER_KINDS:
            mark_handled(conn, mail.sender, replied, ts)
            _add_answered(conn, mail.sender, replied)
        _set(conn, SEEN_TO_KEY, message_id)
        # "reply" and "one_to_one" come from who wrote in the thread before. The answer
        # must not tell that to a sender who may post there but not read, nor to anybody
        # when that message or the channel can no longer be read. The row is made all the same.
        told = [
            a for a, reason in agents.items()
            if reason not in ("reply", "one_to_one")
            or (self._reads and not self._threads.is_hidden(mail.thread, replied if reason == "reply" else None))
        ]
        self.answer = {"to": told, "unresolved": unknown}


class OtherEventHook:
    """Every other bus event (import, channel admin, membership): never mail."""

    def before(self, conn, *, data: dict, redacted, sender, thread, message_id: int) -> None:
        self._mail = None if "admin_action" in data else _mail(data, sender, thread)

    def after(self, conn, *, message_id: int, ts: float) -> None:
        if held_revision(conn) is None:
            return
        if self._mail is not None:
            _add_person(conn, self._mail.thread, self._mail.sender)
        # With messages in between, the mark stays until those are looked at.
        if not has_gap(conn, before=message_id):
            _set(conn, SEEN_TO_KEY, message_id)


def mark_handled(conn, agent_id: str, message_id: int, ts: float) -> int:
    """The agent acknowledged or answered. ``agent_id`` is a verified permanent id,
    compared as it is: a name or another spelling proves nothing.

    Returns how many rows were actually moved to HANDLED.
    """
    cur = conn.execute(
        """UPDATE a2a_delivery SET state = ?, handled_at = ?, next_try_at = NULL
           WHERE agent_id = ? AND message_id = ? AND state != ?""",
        (HANDLED, ts, agent_id, message_id, HANDLED),
    )
    return cur.rowcount


def _add_answered(conn, agent_id: str, message_id: int) -> None:
    """Remember an answered message that had no row for that agent yet.

    When the name list knows it later, the row can be marked handled.
    """
    unresolved = conn.execute(
        "SELECT 1 FROM a2a_unresolved WHERE message_id = ? LIMIT 1", (message_id,)
    ).fetchone()
    if unresolved is None:
        return
    if conn.execute(
        "SELECT 1 FROM a2a_delivery WHERE agent_id = ? AND message_id = ? LIMIT 1",
        (agent_id, message_id),
    ).fetchone() is not None:
        return
    conn.execute("INSERT OR IGNORE INTO a2a_answered (agent_id, message_id) VALUES (?, ?)",
                 (agent_id, message_id))


def _use_stored_acks(conn, message_id: int, data: dict, ts: float) -> None:
    """An agent may acknowledge a message before it has a row for it."""
    acked_by = data.get("acked_by")
    for agent_id in acked_by if isinstance(acked_by, list) else ():
        if isinstance(agent_id, str):
            mark_handled(conn, agent_id, message_id, ts)


def acknowledge(conn, message_id: int, by: str, now: float) -> list | None:
    """Add ``by`` to the ``acked_by`` of a message and mark its row handled.

    Returns the new ``acked_by``, or None when there is no such message. Read and
    written in one transaction, so that two acks at once both stay.
    """
    row = conn.execute(
        "SELECT data_json FROM archive_index WHERE id = ? AND event_type = 'a2a'", (message_id,)
    ).fetchone()
    if row is None:
        return None
    data = _data(row[0])
    acked_by = data.get("acked_by")
    if not isinstance(acked_by, list):
        acked_by = []
    if by not in acked_by:
        acked_by = [*acked_by, by]
    data["acked_by"] = acked_by
    conn.execute(
        "UPDATE archive_index SET data_json = ? WHERE id = ?", (json.dumps(data, default=str), message_id),
    )
    mark_handled(conn, by, message_id, now)
    return acked_by


def skip_to_newest(conn) -> None:
    """Count every bus message as looked at (after a rebuild gave old ones new ids)."""
    if held_revision(conn) is not None:
        _set(conn, SEEN_TO_KEY, _newest(conn))


def _newest(conn) -> int:
    return int(conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM archive_index WHERE event_type = 'a2a'"
    ).fetchone()[0])


# ---------------------------------------------------------------------------
# The name list
# ---------------------------------------------------------------------------

LIST_TYP = "taos-a2a-names"
MAX_BODY_BYTES = 1_500_000
MAX_PAYLOAD_BYTES = 1_000_000
MAX_AGENTS = 10_000
MAX_SIGNATURES = 8
MAX_REVISION_AHEAD = 24 * 3600


class NamesRefused(Exception):
    """The list was not taken; the one in use stays."""

    def __init__(self, status: int, message: str, *, held: int | None = None):
        super().__init__(message)
        self.status = status
        self.held = held


@dataclass(frozen=True)
class NameList:
    """A name list whose signature and content were checked by :func:`read_name_list`."""

    revision: int
    agents: int
    names: dict[str, str]  # name -> permanent id

    @property
    def sha256(self) -> str:
        text = json.dumps(self.names, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def _b64url(value) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("not base64url")
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _json_object(raw: bytes, what: str) -> dict:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise NamesRefused(400, f"{what} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise NamesRefused(400, f"{what} must be an object")
    return value


def _signed(payload: str, signatures: list, public_key: str) -> bool:
    """True when one signature is a valid EdDSA signature of the registry key.

    Only the protected header says which algorithm a signature is; what stands beside
    it is not signed. Unknown algorithms, and headers that demand something we do not
    know (``crit``), do not count.
    """
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # noqa: PLC0415
    from cryptography.hazmat.primitives.serialization import load_pem_public_key  # noqa: PLC0415

    try:
        key = load_pem_public_key(public_key.encode())
    except (ValueError, UnsupportedAlgorithm) as exc:
        raise NamesRefused(503, "the registry key cannot be read") from exc
    if not isinstance(key, Ed25519PublicKey):
        return False
    for entry in signatures:
        if not isinstance(entry, dict):
            continue
        try:
            protected = entry.get("protected")
            header = json.loads(_b64url(protected))
            if not isinstance(header, dict) or header.get("alg") != "EdDSA" or "crit" in header:
                continue
            key.verify(_b64url(entry.get("signature")), f"{protected}.{payload}".encode("ascii"))
            return True
        except (ValueError, RecursionError, InvalidSignature):
            continue
    return False


def _clean_name(value, what: str, is_human) -> str:
    from .registry_auth import HUMAN_SUB_PREFIX, is_human_lookalike  # noqa: PLC0415

    if not isinstance(value, str) or len(value) > MAX_NAME_CHARS or not value.isprintable():
        raise NamesRefused(400, f"{what} must be printable text of at most {MAX_NAME_CHARS} characters")
    name = _normalise_handle(value)
    if not name.strip() or name != name.strip():
        raise NamesRefused(400, f"{what} is empty or has spaces around it")
    bare = unicodedata.normalize("NFKC", value).lstrip("@")
    if bare.startswith(HUMAN_SUB_PREFIX) or is_human_lookalike(bare) or is_human(value) or is_human(name):
        raise NamesRefused(400, f"{what} {value!r} is the id of a human or imitates one")
    return name


def read_name_list(raw: bytes, *, public_key, bus_id: str, is_human=lambda name: False) -> NameList:
    """Check a posted name list and return it, or raise :class:`NamesRefused`.

    Touches no store. A list that is not for this bus or not signed by the registry
    is 401; a list with bad content is 400. ``public_key`` returns the key of the
    registry (PEM). It may ask the registry over the network, so it is only called for
    a list that says it is for this bus.
    """
    outer = _json_object(raw, "the body")
    payload, signatures = outer.get("payload"), outer.get("signatures")
    if outer.get("v") != 1 or isinstance(outer.get("v"), bool):
        raise NamesRefused(400, "'v' must be 1")
    if not isinstance(signatures, list) or not 1 <= len(signatures) <= MAX_SIGNATURES:
        raise NamesRefused(400, f"'signatures' must be a list of 1 to {MAX_SIGNATURES}")
    try:
        decoded = _b64url(payload)
    except ValueError as exc:
        raise NamesRefused(400, "'payload' must be base64url") from exc
    if len(decoded) > MAX_PAYLOAD_BYTES:
        raise NamesRefused(400, f"the payload is over {MAX_PAYLOAD_BYTES} bytes")
    content = _json_object(decoded, "the payload")

    # A token of an agent is signed with the same key. It is no list, and a list must
    # never be usable as a token: `sub` is what makes a token.
    if content.get("typ") != LIST_TYP or "sub" in content:
        raise NamesRefused(401, "the payload is not a name list")
    from .registry_auth import REGISTRY_ISS  # noqa: PLC0415

    if content.get("iss") != REGISTRY_ISS:
        raise NamesRefused(401, "the list is not from the trusted issuer")
    if content.get("aud") != bus_id:
        raise NamesRefused(401, "the list is not for this bus")
    try:
        key = public_key()
    except Exception as exc:  # noqa: BLE001 - registry down or a bad answer
        raise NamesRefused(503, "the registry key is not available") from exc
    if not _signed(payload, signatures, key):
        raise NamesRefused(401, "no valid signature of the registry key")

    revision, agents = content.get("revision"), content.get("agents")
    if not isinstance(revision, int) or isinstance(revision, bool) or not 0 < revision < 2**53:
        raise NamesRefused(400, "'revision' must be a whole number above 0")
    if not isinstance(agents, list) or len(agents) > MAX_AGENTS:
        raise NamesRefused(400, f"'agents' must be a list of at most {MAX_AGENTS}")
    names: dict[str, str] = {}
    for entry in agents:
        if not isinstance(entry, dict) or not isinstance(entry.get("names"), list):
            raise NamesRefused(400, "each agent needs 'agent_id' and a list 'names'")
        agent_id = entry.get("agent_id")
        own = _clean_name(agent_id, "an agent_id", is_human)
        if agent_id.startswith("@"):
            raise NamesRefused(400, "an agent_id must not start with @")
        if own in names and names[own] == agent_id:
            raise NamesRefused(400, f"agent {agent_id!r} is in the list twice")
        for name in (own, *(_clean_name(n, "a name", is_human) for n in entry["names"])):
            if names.setdefault(name, agent_id) != agent_id:
                raise NamesRefused(400, f"the name {name!r} is given to two agents")
    return NameList(revision=revision, agents=len(agents), names=names)


def accept_name_list(conn, names: NameList, threads: Threads, now: float) -> dict:
    """Put a checked list in the place of the one in use. Call inside a transaction."""
    held = held_revision(conn)
    if held is not None:
        if names.revision == held and _setting(conn, SHA_KEY) == names.sha256:
            return {"revision": held, "agents": names.agents, "changed": False}
        if names.revision <= held:
            raise NamesRefused(409, f"this bus holds revision {held}; send a higher one", held=held)
    # Measured from the held revision too: after a list from a clock that was far
    # ahead, the next ones must still get in, one step at a time.
    if names.revision > max(now, held or 0) + MAX_REVISION_AHEAD:
        raise NamesRefused(400, "'revision' is more than 24 hours ahead of the clock of this bus", held=held)

    if held is not None:
        # Messages without rows were sent under the old names.
        fill_gap(conn, threads)
    conn.execute("DELETE FROM a2a_name")
    conn.executemany("INSERT INTO a2a_name (name, agent_id) VALUES (?, ?)", names.names.items())
    if held is None:
        _fill_people(conn)
        # Old messages get no rows. Everything written after the list gets its
        # rows by itself; add_old_rows back-fills what came before it.
        newest = _newest(conn)
        _set(conn, SEEN_TO_KEY, newest)
        _set(conn, ROWS_FROM_KEY, newest)
    else:
        _rename_people(conn)
        _resolve_waiting_names(conn, now, threads)
    _set(conn, REVISION_KEY, names.revision)
    _set(conn, SHA_KEY, names.sha256)
    return {"revision": names.revision, "agents": names.agents, "changed": True}


def _fill_people(conn) -> None:
    """Who wrote where so far. Without it every busy old thread looks like a talk of two."""
    conn.execute("DELETE FROM a2a_thread_people")
    seen = set()
    for thread, sender, text in conn.execute(
        "SELECT app_id, agent_name, data_json FROM archive_index WHERE event_type = 'a2a'"
    ):
        if thread and sender and (thread, sender) not in seen and "admin_action" not in _data(text):
            seen.add((thread, sender))
    for thread, sender in seen:
        _add_person(conn, thread, sender)


def _rename_people(conn) -> None:
    """A spelling that is a known name now becomes the agent it belongs to."""
    rows = conn.execute(
        """SELECT p.thread, p.agent_id, n.agent_id FROM a2a_thread_people p
           JOIN a2a_name n ON n.name = p.agent_id WHERE NOT p.known"""
    ).fetchall()
    for thread, spelling, agent in rows:
        # Only spellings. The id of an agent that left the list stays that agent, also
        # when somebody else has it as a name now.
        conn.execute("DELETE FROM a2a_thread_people WHERE thread = ? AND agent_id = ?", (thread, spelling))
        _put_person(conn, thread, agent, True)


def _resolve_waiting_names(conn, now: float, threads: Threads | None = None) -> None:
    _drop_old_unresolved(conn, now)
    threads = threads or Threads()
    rows = conn.execute(
        """SELECT u.name, u.message_id, n.agent_id, i.agent_name, i.app_id, i.data_json FROM a2a_unresolved u
           JOIN a2a_name n ON n.name = u.name
           JOIN archive_index i ON i.id = u.message_id"""
    ).fetchall()
    for name, message_id, agent, sender, app_id, text in rows:
        if not isinstance(sender, str):
            author = _person(conn, sender)
        elif isinstance(app_id, str):
            # Use the sender as he was in that thread, not the current name of the id.
            author = _author(conn, sender, threads.names(app_id))
        else:
            author = _person(conn, sender)
        if author != agent:
            _write_rows(conn, message_id, now, {agent: "late_name"}, [])
            answered = conn.execute(
                "SELECT 1 FROM a2a_answered WHERE agent_id = ? AND message_id = ? LIMIT 1",
                (agent, message_id),
            ).fetchone()
            if answered is not None:
                mark_handled(conn, agent, message_id, now)
            _use_stored_acks(conn, message_id, _data(text), now)
        conn.execute("DELETE FROM a2a_unresolved WHERE name = ? AND message_id = ?", (name, message_id))


class RefusalLog:
    """At most one line per ``seconds`` about refused lists, with a count.

    The route is open without a token, so a caller must not be able to fill the log.
    """

    def __init__(self, logger, *, seconds: float = 60.0, clock=time.monotonic):
        self._logger = logger
        self._seconds = seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._next = float("-inf")
        self._quiet = 0

    def refused(self, reason: str) -> None:
        with self._lock:
            now = self._clock()
            if now < self._next:
                self._quiet += 1
                return
            more, self._quiet = self._quiet, 0
            self._next = now + self._seconds
        self._logger.warning("a2a names: list refused: %s (%d more refused since the last line)", reason, more)
