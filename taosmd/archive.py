"""Zero-Loss Archive Layer (taOSmd).

Append-only daily archive of every event in the system. Never modified, never
deleted, never summarised. The raw truth, kept indefinitely.

Events include: agent conversations, tool calls, API interactions, decisions,
errors, system state, and optionally user activity (browsing, reading, app usage).

Storage: data/archive/YYYY/MM/DD.jsonl (one JSON line per event, gzipped after day ends).
"""

from __future__ import annotations

import copy
import errno
import gzip
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import time
import threading
import weakref
import asyncio
import zlib
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from . import _db, a2a_delivery, a2a_link, keywrap, migrations

logger = logging.getLogger(__name__)


def _redact_leaves(value: Any) -> Any:
    """Recursively redact secrets from all string leaves in a structure.

    Returns a NEW structure with the same shape:
    - str -> redact_secrets(str)[0]
    - dict -> {k: _redact_leaves(v) for k, v in value.items()}
    - list/tuple -> [_redact_leaves(v) for v in value]
    - anything else -> returned as is
    """
    from .secret_filter import redact_secrets

    if isinstance(value, str):
        return redact_secrets(value)[0]
    if isinstance(value, dict):
        return {k: _redact_leaves(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_leaves(v) for v in value]
    return value


def _splice(text: str, spans) -> str:
    """Replace each span of ``text`` with its placeholder (spans are disjoint, sorted)."""
    parts: list[str] = []
    prev = 0
    for span in spans:
        parts.append(text[prev:span.start])
        parts.append(span.replacement)
        prev = span.end
    parts.append(text[prev:])
    return "".join(parts)


def _scan_tree(value: Any, path: list, hits: list) -> Any:
    """Redact every string leaf of a JSON-plain structure, once.

    Returns a NEW structure whose secret spans are replaced by their
    placeholders and appends ``(path, original_text, spans)`` to ``hits`` for
    each leaf that had any. ``path`` addresses the leaf the way the sealed
    ``enc_spans`` entries do (dict keys and list indexes).
    """
    from .secret_filter import find_secret_spans

    if isinstance(value, str):
        if not value:
            return value
        spans = find_secret_spans(value)
        if not spans:
            return value
        hits.append((path, value, spans))
        return _splice(value, spans)
    if isinstance(value, dict):
        return {k: _scan_tree(v, path + [k], hits) for k, v in value.items()}
    if isinstance(value, list):
        return [_scan_tree(v, path + [i], hits) for i, v in enumerate(value)]
    return value


_FTS_STOPWORDS = frozenset(
    {
        "when",
        "did",
        "what",
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "is",
        "was",
        "do",
        "does",
        "how",
        "who",
        "where",
        "and",
        "or",
        "my",
        "your",
    }
)


def _fts_match_query(text: str) -> str | None:
    """Turn a free-text question into an FTS5 MATCH expression.

    Splits on word characters, drops single-character tokens and English
    stopwords (falling back to the raw tokens if that empties the list),
    de-duplicates keeping order, quotes each term and ORs them together so a
    turn matching any term is returned. Returns None when there are no terms.
    """
    terms = re.findall(r"\w+", text.lower())
    filtered = [t for t in terms if len(t) > 1 and t not in _FTS_STOPWORDS]
    if not filtered:
        filtered = terms
    seen: set[str] = set()
    quoted: list[str] = []
    for term in filtered:
        if term not in seen:
            seen.add(term)
            quoted.append('"' + term + '"')
    if not quoted:
        return None
    return " OR ".join(quoted)


#: ``app_id`` of an entry with versions (see ``api.ingest_batch``) starts with this.
_ENTRY_PREFIX = "entry:"


def entry_app_id(project: str | None, source_path: str, entry_key: str) -> str:
    """The ``app_id`` all versions of one entry share. A hash: the path and the
    key stay in the redacted data only."""
    name = json.dumps([project or None, source_path, entry_key])
    return _ENTRY_PREFIX + hashlib.sha256(name.encode()).hexdigest()


class _EntryRows:
    """The rows of entries with versions, and which of them are outdated.

    Kept in memory between searches: after a write only the new rows are read.
    """

    #: Every entry. ``;`` is the character after ``:``. Answered from the index on app_id.
    ALL = f"app_id >= '{_ENTRY_PREFIX}' AND app_id < '{_ENTRY_PREFIX[:-1]};'"

    def __init__(self) -> None:
        self._stamp: tuple | None = None
        self._forget()

    def _forget(self) -> None:
        self.out: dict[int, int] = {}
        self._entries: dict[tuple, list[tuple[int, int, bool]]] = {}
        self._last = 0
        self._seen = (0, 0)  # number of rows, sum of their ids

    def add(self, conn, where: str, params=()) -> None:
        changed = set()
        for row in conn.execute(
            "SELECT id, event_type, agent_name, app_id, data_json FROM archive_index "
            f"WHERE {where} ORDER BY id", params,
        ):
            self._last = max(self._last, row["id"])
            self._seen = (self._seen[0] + 1, self._seen[1] + row["id"])
            if row["event_type"] != EVENT_CONVERSATION:
                continue
            try:
                meta = json.loads(row["data_json"])["metadata"]
                version = (meta["version"] + 0, -row["id"], bool(meta.get("removed")))
            except (ValueError, TypeError, KeyError, AttributeError):
                continue  # not written by ingest_batch
            key = (row["agent_name"], row["app_id"])
            self._entries.setdefault(key, []).append(version)
            changed.add(key)
        for key in changed:
            versions = self._entries[key]
            _, newest, removed = max(versions)
            for _, row_id, _ in versions:
                if row_id != newest or removed:
                    self.out[-row_id] = -newest
                else:
                    self.out.pop(-row_id, None)

    def read(self, conn) -> dict[int, int]:
        # data_version: commits of other connections. total_changes: our own writes.
        stamp = (id(conn), conn.execute("PRAGMA data_version").fetchone()[0], conn.total_changes)
        if stamp != self._stamp:
            self.add(conn, f"{self.ALL} AND id > ?", (self._last,))
            there = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(id), 0) FROM archive_index WHERE {self.ALL}"
            ).fetchone()
            if tuple(there) != self._seen:
                # An index rebuild took rows away or put some in between.
                self._forget()
                self.add(conn, self.ALL)
            self._stamp = stamp
        return self.out


def _scope_clause(
    agents: list[str] | None, project: str | None, prefix: str = ""
) -> tuple[str, list]:
    """SQL (starting with " AND ") and values that keep one scope's rows, "" for no scope."""
    sql, params = "", []
    if agents:
        marks = ",".join("?" for _ in agents)
        sql += f" AND ({prefix}agent_name IS NULL OR {prefix}agent_name IN ({marks}))"
        params.extend(agents)
    if project is not None:
        sql += f" AND ({prefix}project IS NULL OR {prefix}project = ?)"
        params.append(project)
    return sql, params


def _fts_content(event_type: str, summary: str, data: dict) -> str:
    """The searchable text of one record, from its already redacted ``data``.

    An agent message keeps its text in ``body`` and its summary is only the
    start of it, so the body stands alone: with the summary in front its first
    200 characters would count twice.
    """
    if event_type == EVENT_A2A:
        body = data.get("body")
        if isinstance(body, str) and body.strip():
            return _escape_surrogates(body)
    parts = [summary]
    for key in ("content", "text", "msg", "query", "tool", "result", "error"):
        val = data.get(key)
        if val and isinstance(val, str):
            parts.append(_escape_surrogates(val))
    return " ".join(parts)


# Code points SQLite TEXT columns cannot store: lone surrogates (and half of a
# surrogate pair). The raw JSONL line is the source of truth and keeps the
# original text byte-for-byte (JSON round-trips surrogates losslessly); this
# only sanitises the derived index copy so it can be bound. Nothing is dropped.
_SURROGATE_RE = re.compile(r"[\uD800-\uDFFF]")


def _escape_surrogates(text: str | None) -> str | None:
    """Return ``text`` with lone surrogates escaped as backslash-u-XXXX.

    SQLite's TEXT binding UTF-8-encodes strictly and rejects surrogates with
    UnicodeEncodeError. Escaped text binds cleanly and round-trips through the
    raw JSONL line, which holds the unescaped original. Two halves that form a
    pair are joined first, as JSON does when the raw line is read back, so
    record() and rebuild() index the same text.
    """
    if text is None or not isinstance(text, str) or not _SURROGATE_RE.search(text):
        return text
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
    return _SURROGATE_RE.sub(lambda match: "\\u%04x" % ord(match.group(0)), text)


class _NotIndexable(ValueError):
    """A raw record holds a value the index has no column type for."""


def _index_text(value: Any) -> str | None:
    """A header value (type, agent, app, project, summary) as the index stores it.

    Numbers become text, as SQLite's TEXT columns always stored them.
    """
    if value is None or isinstance(value, str):
        return _escape_surrogates(value)
    if isinstance(value, int) and -(2**63) <= value < 2**63:
        return str(int(value))
    if isinstance(value, float):
        return str(value)
    raise _NotIndexable(f"cannot index a {type(value).__name__} here")


def _index_time(value: Any) -> float | str:
    """A raw timestamp as the index stores it (text that is no number stays text)."""
    if isinstance(value, str):
        return _escape_surrogates(value)
    try:
        number = float(value)
    except (TypeError, OverflowError):
        raise _NotIndexable(f"cannot index this {type(value).__name__} as a time") from None
    if number != number:  # NaN would be stored as NULL
        raise _NotIndexable("cannot index NaN as a time")
    return number


def _parse_record(line: str | bytes) -> dict | None:
    """The record on a raw line, or None when the line does not hold one.

    ValueError covers broken JSON, bad UTF-8 and integers with more digits than
    Python converts; RecursionError covers absurdly deep nesting.
    """
    try:
        record = json.loads(line.strip())
    except (ValueError, TypeError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def _record_seq(record: dict) -> int | None:
    """The record's seq. One so big that no id could follow it counts as none."""
    seq = record.get("seq")
    if isinstance(seq, int) and not isinstance(seq, bool) and 0 < seq < 2**62:
        return seq
    return None


def _record_sha(record: dict) -> str:
    sha256 = record.get("sha256")
    return sha256 if isinstance(sha256, str) else ""


# Event types
EVENT_CONVERSATION = "conversation"       # Agent chat message (user or agent)
EVENT_TOOL_CALL = "tool_call"             # Agent tool invocation + result
EVENT_API_CALL = "api_call"               # External API request + response
EVENT_DECISION = "decision"               # Decision point with chosen path
EVENT_ERROR = "error"                     # Error with context and resolution
EVENT_SYSTEM = "system"                   # System state change (agent start/stop, etc.)
EVENT_APP_USAGE = "app_usage"             # User opened/closed/interacted with an app
EVENT_CONTENT_VIEW = "content_view"       # User viewed a post, page, thread, video
EVENT_SEARCH = "search"                   # User searched for something
EVENT_INGEST = "ingest"                   # Content ingested into knowledge base
EVENT_MONITOR = "monitor"                 # Monitoring event (poll, change detected)
EVENT_A2A = "a2a"                         # Agent-to-agent message bus message

ALL_EVENT_TYPES = [
    EVENT_CONVERSATION, EVENT_TOOL_CALL, EVENT_API_CALL, EVENT_DECISION,
    EVENT_ERROR, EVENT_SYSTEM, EVENT_APP_USAGE, EVENT_CONTENT_VIEW,
    EVENT_SEARCH, EVENT_INGEST, EVENT_MONITOR, EVENT_A2A,
]

# User activity events are opt-in
USER_ACTIVITY_EVENTS = {EVENT_APP_USAGE, EVENT_CONTENT_VIEW, EVENT_SEARCH}

# Index schema for fast lookups (the JSONL files are the source of truth)
INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS archive_index (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    event_type TEXT NOT NULL,
    agent_name TEXT,
    app_id TEXT,
    project TEXT,
    summary TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL,
    line_number INTEGER NOT NULL,
    data_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_archive_ts ON archive_index(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_archive_type ON archive_index(event_type);
CREATE INDEX IF NOT EXISTS idx_archive_agent ON archive_index(agent_name);
CREATE INDEX IF NOT EXISTS idx_archive_app ON archive_index(app_id);

CREATE TABLE IF NOT EXISTS archive_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS archive_fts USING fts5(
    summary,
    content,
    content_rowid='id',
    tokenize='porter unicode61'
);
"""

A2A_ALARM_STATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS a2a_alarm_state (
    alarm_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    last_fire_ts REAL,
    last_cleared_ts REAL,
    PRIMARY KEY (alarm_key, fingerprint)
);
CREATE INDEX IF NOT EXISTS idx_a2a_alarm_state_key_fp ON a2a_alarm_state(alarm_key, fingerprint);
"""

A2A_IMPORT_DEDUP_SCHEMA = """
CREATE TABLE IF NOT EXISTS a2a_import_dedup (
    key TEXT PRIMARY KEY,
    row_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_a2a_import_dedup_key ON a2a_import_dedup(key);
"""

INDEX_SCHEMA = INDEX_SCHEMA + A2A_ALARM_STATE_SCHEMA + A2A_IMPORT_DEDUP_SCHEMA + a2a_delivery.SCHEMA + a2a_link.SCHEMA

# Errnos for which opening or fsyncing a directory is unsupported and must be
# skipped quietly (None, e.g. ENOTSUP on platforms without it, is filtered out).
_DIR_FSYNC_SKIP_ERRNOS = tuple(
    e
    for e in (
        errno.EINVAL,
        errno.EBADF,
        getattr(errno, "ENOTSUP", None),
    )
    if e is not None
)


# The file names the keys code writes under wraps/ (hybrid log per key, spool log
# per spool key): anything else in such a directory is archive data.
_WRAP_LOG_NAME = re.compile(r"(?:[0-9a-f]{64}|spool-[0-9a-f]{16})\.jsonl")


def _inside(path: Path, root: Path) -> bool:
    try:
        Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
        return True
    except ValueError:
        pass
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


class WriteSignal:
    """Counts writes and wakes the threads that wait for the next one."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._count = 0

    def count(self) -> int:
        with self._changed:
            return self._count

    def bump(self) -> None:
        with self._changed:
            self._count += 1
            self._changed.notify_all()

    def wait(self, seen: int, timeout: float) -> bool:
        """Wait until the count is not ``seen``. False when ``timeout`` is over first."""
        with self._changed:
            return self._changed.wait_for(lambda: self._count != seen, timeout)


class ArchiveStore:
    """Append-only event archive with daily JSONL files and SQLite index."""

    # Re-wrapping spooled keys is bounded in time at both ends of a store's life:
    # init drains for at most this long (a short-lived process still makes
    # progress), then leaves the rest to a background task; close() drains for at
    # most this long. Whatever is not drained stays on disk for the next open.
    INIT_DRAIN_SECONDS = 1.0
    CLOSE_DRAIN_SECONDS = 5.0
    # A drain with a time limit waits this much longer for the step it is in. After
    # that the step (a stalled disk, say) is left to its worker thread, so open and
    # close always return; nothing is deleted before it was verified.
    STEP_GRACE_SECONDS = 5.0
    # close() waits at most this long for records still being written.
    INFLIGHT_WAIT_SECONDS = 5.0

    def __init__(
        self,
        archive_dir: str | Path = "data/archive",
        index_path: str | Path = "data/archive-index.db",
        keys_dir: str | Path | None = None,
    ):
        self._archive_dir = Path(archive_dir)
        self._index_path = str(index_path)
        # Sealing key material: never under the archive dir. Treat it like the
        # install private key when copying or backing up the data directory.
        self._keys_dir = Path(keys_dir) if keys_dir is not None else Path(self._index_path).parent / "keys"
        # Either directory containing the other would make the archive scans and
        # compression touch key material, or the keys code touch archive files:
        # refuse to seal there (the archive itself keeps working).
        nested = _inside(self._keys_dir, self._archive_dir) or _inside(self._archive_dir, self._keys_dir)
        self._keys_refuse = "keys_dir_in_archive" if nested else None
        # Scans skip only the wrap logs and spool keys, resolved once (a prefix
        # compare per file, no filesystem calls).
        skip = set()
        for sub in (keywrap.WRAPS_DIR, keywrap.SPOOL_DIR):
            for base in (os.path.abspath(self._keys_dir), os.path.realpath(self._keys_dir)):
                skip.add(os.path.join(base, sub) + os.sep)
        self._keys_skip = tuple(skip)
        self._outdated = _EntryRows()
        self._rewrap_task: asyncio.Task | None = None
        self._closing = False  # stops a re-wrap between two steps
        self._shutting = False  # close() has begun: no new background re-wrap
        self._sealer: keywrap.Sealer | None = None
        self._conn: sqlite3.Connection | None = None
        self._current_file: Any = None
        self._current_date: str = ""
        self._user_tracking_enabled: bool = False
        # In-memory line counts per JSONL path, avoids re-reading the whole
        # daily file on every write. Seeded from disk the first time a path
        # is seen; reset naturally per path across daily rollover.
        self._line_counts: dict[str, int] = {}
        # Write lock: serialises sequence allocation, the raw JSONL write and
        # the index insert so a record's id is fixed before the line lands.
        # One lock per event loop: a store opened on one loop and used from another
        # (in one thread, one after the other) must not wait on a lock of a dead loop.
        self._write_locks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
        self._inflight = 0  # records past their argument checks (close waits for them)
        # Monotonically increasing record sequence. Seeded on init (see
        # _seed_seq_counter); every increment is durably persisted before the
        # raw write so restarts never reuse a value.
        self._seq_counter: int = 0
        # Legacy id map watermark: highest index id for which we have appended
        # entries to the legacy-id-map. Stored in archive_settings to avoid
        # re-scanning raw files on every init.
        self._legacy_map_watermark: int = 0
        self._warned_files: set[str] = set()
        # Rows the last legacy-map pass could not read (see _extend_legacy_map).
        self._legacy_unreadable: int = 0
        # Set of directory paths whose fsync failed and must be retried. A newly
        # created file's parent is added before its first fsync attempt. On each
        # record we retry every pending directory; a path is removed only when
        # its fsync succeeds. This survives day, month and year boundaries.
        self._dir_sync_pending: set[Path] = set()
        # Track which pending directories we have already warned about, to avoid
        # log flooding. Cleared when a directory's fsync succeeds.
        self._dir_sync_warned: set[Path] = set()
        # Bumped after every committed bus message (see record), so an open
        # /a2a/stream sends it at once. Other events do not bump it.
        self.a2a_written = WriteSignal()

    async def init(self) -> None:
        self._archive_dir.mkdir(parents=True, exist_ok=True)
        Path(self._index_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = _db.connect(self._index_path)
        self._conn.row_factory = sqlite3.Row
        _db.run_schema(self._conn, INDEX_SCHEMA)
        self._conn.commit()
        # Schema versioning and upgrades (subsumes the old hand-rolled
        # `project` back-fill). Must complete before the first SELECT below.
        migrations.migrate(self._conn, "archive_index")
        # Load user tracking preference
        row = self._conn.execute(
            "SELECT value FROM archive_settings WHERE key = 'user_tracking_enabled'"
        ).fetchone()
        self._user_tracking_enabled = bool(row and row["value"] == "true")
        # Seed the record sequence counter so restarts never reuse an id.
        self._seed_seq_counter()
        # Build the legacy id map for index rows whose raw line has no seq
        # (written by older code). Idempotent; only rows above the stored
        # watermark are examined, so a reopen costs one indexed query.
        try:
            # A store last opened by code that let the watermark pass unmapped
            # rows needs one full look; after that the watermark and the
            # pending marker are trustworthy and a reopen is one query.
            audited = self._read_int_setting(self.LEGACY_MAP_AUDITED_KEY) > 0
            # Read after the flag, so the watermark is at least as new as it.
            self._load_legacy_map_watermark()
            self._extend_legacy_map(only_above_watermark=audited)
            if not audited:
                self._conn.execute(
                    """INSERT INTO archive_settings (key, value) VALUES (?, '1')
                       ON CONFLICT(key) DO UPDATE SET value = '1'""",
                    (self.LEGACY_MAP_AUDITED_KEY,),
                )
                self._conn.commit()
        except OSError:
            # Read-only directory: rebuild() retries and raises if it still
            # cannot write the map.
            logger.warning("could not extend the legacy id map on open", exc_info=True)
        try:
            self._index_message_bodies()
        except Exception as exc:
            # Only the search text is behind; the next open tries again. The
            # error is named by type alone: its message could quote a row.
            self._conn.rollback()
            logger.warning(
                "could not add message texts to the search index on open: %s", type(exc).__name__
            )
        # Sealing has its own state and never makes init fail: Sealer.open()
        # does not raise, and a failed re-wrap only leaves the spool in place.
        self._sealer = keywrap.Sealer(self._keys_dir, refuse=self._keys_refuse)
        self._sealer.known_kid = self._read_install_key_id()
        self._sealer.open()
        # Re-wrapping spooled keys: a bounded pass here (a process that opens the
        # store, records and exits still makes progress), the rest in a background
        # task. The re-wrap takes no archive lock (it only touches key files, under
        # the keywrap file locks), so a task left behind on a finished loop can
        # never strand a lock.
        self._closing = self._shutting = False
        try:
            drained = await self.rewrap_spool(budget=self.INIT_DRAIN_SECONDS)
        except Exception:
            logger.warning("could not re-wrap spooled secret keys on open", exc_info=True)
            drained = {"complete": True}
        self._remember_install_key()
        if not drained.get("complete", True):
            self._rewrap_task = asyncio.ensure_future(self._background_rewrap())

    def _index_message_bodies(self) -> int:
        """Make the whole text of older agent messages searchable; returns the rows changed.

        Older versions put only a message's summary (200 characters) in the
        search index. The text comes from ``archive_index``, never from the raw
        files, because some rows exist only there. Each open looks at the rows
        added since the last one, so messages an older version wrote after a
        downgrade are picked up too. Nothing but the search text is written.
        A row whose text cannot be made ready is skipped and logged by its id.
        """
        changed = skipped = 0
        while True:
            top = self._conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM archive_index"
            ).fetchone()[0]
            if top <= self._read_int_setting(self.FTS_BODY_KEY):
                if skipped:
                    logger.warning("%d messages were left with their short search text", skipped)
                return changed
            # Short steps, each saved: a stop half way loses nothing and other
            # processes can write in between.
            self._conn.execute("BEGIN IMMEDIATE")
            # Read again under the write lock: another process may have done it.
            done = self._read_int_setting(self.FTS_BODY_KEY)
            # Counted in rows, not ids: ids from a damaged raw file can have huge gaps.
            step = self._conn.execute(
                "SELECT id FROM archive_index WHERE id > ? AND id <= ? ORDER BY id LIMIT 1 OFFSET ?",
                (done, top, self.FTS_BODY_STEP - 1),
            ).fetchone()
            upto = step[0] if step else max(done, top)
            rows = self._conn.execute(
                """SELECT a.id, a.summary, a.data_json, f.rowid AS fts_id, f.content
                   FROM archive_index a LEFT JOIN archive_fts f ON f.rowid = a.id
                   WHERE a.id > ? AND a.id <= ? AND a.event_type = ?""",
                (done, upto, EVENT_A2A),
            ).fetchall()
            for row in rows:
                try:
                    data = json.loads(row["data_json"] or "{}")
                except (ValueError, TypeError, RecursionError):
                    continue
                body = data.get("body") if isinstance(data, dict) else None
                if not isinstance(body, str) or body == row["content"]:
                    continue
                try:
                    text = _fts_content(EVENT_A2A, "", {"body": _redact_leaves(body)})
                except Exception as exc:
                    skipped += 1
                    logger.warning(
                        "message %d keeps its short search text: %s", row["id"], type(exc).__name__
                    )
                    continue
                if not text.strip() or text == row["content"]:
                    continue
                if row["fts_id"] is None:
                    self._conn.execute(
                        "INSERT INTO archive_fts (rowid, summary, content) VALUES (?, ?, ?)",
                        (row["id"], row["summary"], text),
                    )
                else:
                    self._conn.execute(
                        "UPDATE archive_fts SET content = ? WHERE rowid = ?", (text, row["id"])
                    )
                changed += 1
            self._raise_setting_to(self.FTS_BODY_KEY, upto)
            self._conn.commit()

    async def wait_background(self) -> None:
        """Wait for the re-wrap that init started (it ends on its own)."""
        task = self._rewrap_task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    def _drain_if_due(self) -> None:
        """Start a re-wrap when the hybrid wrap works again after this store spooled keys."""
        task, sealer = self._rewrap_task, self._sealer
        if self._shutting or sealer is None or not sealer.drain_due:
            return
        if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
            return  # still at work; the next record with a secret looks again
        if sealer.take_drain_due():
            self._rewrap_task = asyncio.ensure_future(self._background_rewrap())

    async def _background_rewrap(self) -> None:
        try:
            await self.rewrap_spool()
        except Exception:
            logger.warning("could not re-wrap spooled secret keys in the background", exc_info=True)
        self._remember_install_key()

    async def close(self) -> None:
        self._closing = self._shutting = True
        task, self._rewrap_task = self._rewrap_task, None
        if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # Drain what is left, within a time bound; the rest is drained next time.
        self._closing = False
        try:
            await self.rewrap_spool(budget=self.CLOSE_DRAIN_SECONDS)
        except Exception:
            logger.warning("could not re-wrap spooled secret keys on close", exc_info=True)
        self._remember_install_key()
        self._closing = True
        # Records in flight (a wrap off the loop, a transaction) finish first.
        # A record abandoned mid-wrap on a loop that no longer runs can never finish,
        # so the wait is bounded; whatever it did not finish stays on disk (an
        # unreferenced wrap is harmless) and its caller never got an id.
        give_up = time.monotonic() + self.INFLIGHT_WAIT_SECONDS
        while self._inflight and time.monotonic() < give_up:
            await asyncio.sleep(0.005)
        if self._inflight:
            logger.warning("closing with %d record(s) still unfinished (abandoned on another loop?)", self._inflight)
        async with self._write_lock:
            self._close_resources()

    def _close_resources(self) -> None:
        if self._sealer is not None:
            self._sealer.close()
        if self._current_file:
            self._current_file.close()
            self._current_file = None
        if self._conn:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @property
    def user_tracking_enabled(self) -> bool:
        return self._user_tracking_enabled

    async def set_user_tracking(self, enabled: bool) -> None:
        """Enable or disable user activity tracking (opt-in)."""
        self._user_tracking_enabled = enabled
        self._conn.execute(
            """INSERT INTO archive_settings (key, value) VALUES ('user_tracking_enabled', ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            ("true" if enabled else "false",),
        )
        self._conn.commit()

    async def get_a2a_inbox_cursor(self, consumer: str) -> int:
        """Return the last-seen message id for ``consumer``'s inbox, or 0."""
        row = self._conn.execute(
            "SELECT value FROM archive_settings WHERE key = ?",
            (f"a2a_inbox_cursor_{consumer}",),
        ).fetchone()
        return int(row["value"]) if row else 0

    async def set_a2a_inbox_cursor(self, consumer: str, cursor_id: int) -> None:
        """Persist ``consumer``'s inbox cursor to ``cursor_id``."""
        self._conn.execute(
            """INSERT INTO archive_settings (key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
            (f"a2a_inbox_cursor_{consumer}", str(cursor_id)),
        )
        self._conn.commit()

    async def record_alarm_dedup(
        self, alarm_key: str, fingerprint: str, now: float, cleared_ts: float | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO a2a_alarm_state (alarm_key, fingerprint, last_fire_ts, last_cleared_ts)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(alarm_key, fingerprint) DO UPDATE SET
                   last_fire_ts = excluded.last_fire_ts,
                   last_cleared_ts = excluded.last_cleared_ts""",
            (alarm_key, fingerprint, now, cleared_ts),
        )
        self._conn.commit()

    async def get_alarm_dedup(self, alarm_key: str, fingerprint: str) -> dict | None:
        row = self._conn.execute(
            "SELECT last_fire_ts, last_cleared_ts FROM a2a_alarm_state WHERE alarm_key = ? AND fingerprint = ?",
            (alarm_key, fingerprint),
        ).fetchone()
        if row is None:
            return None
        return {"last_fire_ts": row[0], "last_cleared_ts": row[1]}

    async def clear_alarm_key(self, alarm_key: str, now: float) -> None:
        self._conn.execute(
            "UPDATE a2a_alarm_state SET last_cleared_ts = ? WHERE alarm_key = ?",
            (now, alarm_key),
        )
        self._conn.commit()

    async def record_import_dedup(self, key: str, row_id: int) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO a2a_import_dedup (key, row_id) VALUES (?, ?)",
            (key, row_id),
        )
        self._conn.commit()

    async def get_import_dedup(self, key: str) -> dict | None:
        row = self._conn.execute(
            "SELECT key, row_id FROM a2a_import_dedup WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {"key": row[0], "row_id": row[1]}

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _get_daily_path(self, ts: float) -> Path:
        """Get the JSONL file path for a given timestamp."""
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return self._archive_dir / f"{dt.year}" / f"{dt.month:02d}" / f"{dt.day:02d}.jsonl"

    @staticmethod
    def _fsync_dir_once(dir_path: Path) -> bool:
        """fsync a directory once so a newly created file's entry survives power loss.

        Returns True when the directory fsync is done or safely skippable, False
        when it failed and must remain pending for a later retry.

        Skips quietly where directory fsync is unsupported (EINVAL, EBADF, or
        ENOTSUP when present; ENOTSUP is looked up with getattr because not
        every platform defines it). On Windows os.O_DIRECTORY is absent, so the
        directory fsync is skipped entirely. Open failures with unsupported
        errnos are skipped quietly; other failures (open or fsync) return False
        so the caller can retry and log with its own rate-limiting.
        """
        o_directory = getattr(os, "O_DIRECTORY", None)
        if o_directory is None:
            # Directory fsync is not supported on this platform (e.g. Windows).
            return True
        dir_fd = None
        try:
            dir_fd = os.open(dir_path, os.O_RDONLY | o_directory)
        except OSError as exc:
            if exc.errno in _DIR_FSYNC_SKIP_ERRNOS:
                return True
            return False
        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno in _DIR_FSYNC_SKIP_ERRNOS:
                return True
            # Fsync failure with a non-skippable errno: return False so the
            # caller can retry and log with its own rate-limiting.
            return False
        finally:
            if dir_fd is not None:
                os.close(dir_fd)
        return True

    def _ensure_file(self, ts: float) -> tuple[Any, str]:
        """Ensure the daily JSONL file is open for writing.

        Files are one-per-day (YYYY/MM/DD.jsonl), so the open handle must
        roll over at day boundaries: keying the check on anything coarser
        (e.g. the year/month parent directory) would keep appending to
        yesterday's file after midnight UTC while the index points at
        today's, corrupting file_path/line_number provenance.
        """
        path = self._get_daily_path(ts)
        date_str = str(path)
        if self._current_date != date_str:
            if self._current_file:
                self._current_file.close()
            # Queue the containing directory of every directory we are about to
            # create, so the new directory's entry in its parent survives power
            # loss (archive root for a new year, the year for a new month).
            d = path.parent
            while True:
                if not d.exists():
                    self._dir_sync_pending.add(d.parent)
                if d == self._archive_dir or d.parent == d:
                    break
                d = d.parent
            path.parent.mkdir(parents=True, exist_ok=True)
            self._current_file = open(path, "a", encoding="utf-8")
            self._current_date = date_str
            # New file's parent directory needs an fsync so its entry survives
            # power loss. Add it to the pending set; we'll attempt it below
            # along with any other pending directories.
            self._dir_sync_pending.add(path.parent)
        # Retry every pending directory fsync. This is cheap and usually the
        # set is empty or has one entry. Remove a path only when its fsync
        # succeeds.
        still_pending: set[Path] = set()
        for pending_path in self._dir_sync_pending:
            if self._fsync_dir_once(pending_path):
                # Success: clear any warning state for this directory.
                self._dir_sync_warned.discard(pending_path)
            else:
                # Still failed: keep it pending.
                still_pending.add(pending_path)
                # Log a warning at most once per directory until it succeeds.
                if pending_path not in self._dir_sync_warned:
                    logger.warning(
                        "directory sync failed for %s; will retry on next record",
                        pending_path,
                    )
                    self._dir_sync_warned.add(pending_path)
        self._dir_sync_pending = still_pending
        return self._current_file, str(path)

    @staticmethod
    def _check_record_args(data, summary) -> None:
        """TypeError before any write for arguments the store cannot hold.

        Master rejected a non-string summary before writing anything, and a value
        the index cannot bind used to leave an orphan raw line that made every
        later rebuild() fail. Reject up front, so nothing reaches the raw file.
        """
        if not isinstance(summary, str):
            raise TypeError(f"summary must be a string, not {type(summary).__name__}")
        if not isinstance(data, dict):
            raise TypeError(f"data must be a dict, not {type(data).__name__}")

    def _scan_secrets(self, summary: str, data: dict):
        """Find every secret on the ORIGINAL text of the summary and of every string leaf.

        Returns ``(plain, red_summary, red_data, hits)``: a JSON-plain snapshot of
        ``data`` (tuples become lists, non-JSON leaves become str()), the same
        trees with each secret span replaced by its placeholder, and
        ``hits = [(path, original_text, spans)]``. Pure and linear; no key work.
        """
        from .secret_filter import find_secret_spans

        plain = json.loads(json.dumps(data, default=str))
        hits: list = []
        red_data = _scan_tree(plain, ["data"], hits)
        red_summary = summary
        if summary:
            spans = find_secret_spans(summary)
            if spans:
                hits.append((["summary"], summary, spans))
                red_summary = _splice(summary, spans)
        return plain, red_summary, red_data, hits

    def _seal_prepare(self, hits: list):
        """Make and persist the wrap of a fresh data key: ``(dek, dek_id, line_key)`` or None.

        Blocking (locks, fsync): run it off the event loop. The wrap is on disk
        before this returns, so before the line is written. None means nothing
        could wrap (the state says why) and the record is redacted instead.
        """
        sealer = self._sealer
        if sealer is None:
            return None
        dek, dek_id, line_key = os.urandom(32), secrets.token_hex(8), secrets.token_hex(16)
        try:
            sealer.wrap(dek, dek_id, line_key)
        except keywrap.SealingUnavailable:
            return None  # state and reason are already set and logged once
        except Exception as exc:
            logger.error("wrapping a record key failed (%s); its secrets are redacted", type(exc).__name__)
            return None
        return dek, dek_id, line_key

    def _seal_finish(self, prep, hits, red_summary, red_data, orig_summary, orig_data, *, seq, event_type, agent_name,
                     app_id, project, ts) -> dict:
        """The extra line keys for a record with secrets, once its seq is known.

        Sealed: ``secret_schema``, ``seal``, ``enc_paths``, ``enc_spans`` (see
        taosmd.secret_spans). Otherwise the secret stays redacted and the line
        says ``"sealing": "unavailable"``. A secret is never written in the clear.
        """
        sealer = self._sealer
        if prep is not None:
            try:
                from .secret_spans import seal_record

                dek, dek_id, line_key = prep
                return seal_record(
                    hits=hits, summary=red_summary, data=red_data, original_summary=orig_summary,
                    original_data=orig_data, dek=dek, dek_id=dek_id,
                    line_key=line_key, seq=seq, app_id=app_id, agent_name=agent_name,
                    project=project, event_type=event_type, ts=ts,
                )
            except Exception as exc:
                # Type only: never a message that could carry text from the record.
                logger.error("sealing a record failed (%s); its secrets are redacted", type(exc).__name__)
        if sealer is not None:
            sealer.counts["redacted"] += 1
        return {"sealing": "unavailable"}

    async def record(
        self,
        event_type: str,
        data: dict,
        agent_name: str | None = None,
        app_id: str | None = None,
        summary: str = "",
        project: str | None = None,
        *,
        a2a_hook=None,
    ) -> int:
        """Record an event to the archive. Returns the index row ID.

        The id is a record sequence number allocated before the raw write and
        stored in the JSONL line (``seq``), so an index rebuild can restore it.
        Everything after the allocation runs in one SQLite transaction (opened
        with BEGIN IMMEDIATE, which also serialises writers in other processes):

            allocate seq -> write the raw line and flush -> INSERT the index
            row with id = seq -> update the counter -> COMMIT

        On ANY exception the transaction is rolled back and the error is
        re-raised, so the connection is never left inside a transaction and the
        next call works. A raw line may remain without an index row after a
        failure; that is acceptable (raw files are never rewritten) and a later
        ``rebuild()`` indexes it.

        ``a2a_hook`` is for ``service.a2a_send`` only: the
        :class:`~taosmd.a2a_delivery.MailHook` that writes who a bus message is for,
        in the same transaction. A bus event recorded without it is not mail.
        """
        # Refuse values the index cannot store, before any write (redact_secrets
        # already refuses a summary that is not a string).
        for field, value in (
            ("event_type", event_type), ("agent_name", agent_name), ("app_id", app_id), ("project", project),
        ):
            if not isinstance(value, str) and (value is not None or field == "event_type"):
                expected = "a string" if field == "event_type" else "a string or None"
                raise TypeError(f"archive.record() {field} must be {expected}, got {type(value).__name__}")

        # Skip user activity events if tracking is disabled
        if event_type in USER_ACTIVITY_EVENTS and not self._user_tracking_enabled:
            return -1

        self._check_record_args(data, summary)
        self._inflight += 1
        try:
            return await self._record_checked(event_type, data, agent_name, app_id, summary, project, a2a_hook)
        finally:
            self._inflight -= 1

    async def _record_checked(self, event_type, data, agent_name, app_id, summary, project, a2a_hook) -> int:
        # Deep-copy caller's data so we never mutate it. A bare deepcopy can
        # raise on values that cannot be copied (e.g. threading.Lock() -> "cannot
        # pickle '_thread.lock' object"); on ANY Exception fall back to a
        # JSON-plain snapshot. The caller's dict must still never change, and
        # the JSONL line is byte-identical to master's for the same input
        # (json.dumps(event, default=str)).
        try:
            data = copy.deepcopy(data)
        except Exception:
            data = json.loads(json.dumps(data, default=str))

        ts = time.time()
        # Find secrets on the ORIGINAL text of every string leaf (summary and
        # all of data). ``derived`` is the redacted copy used for the index and FTS.
        # The summary is first read the way JSON gives it back from the raw line (two
        # surrogate halves are one character), so the span offsets fit the stored text.
        summary = json.loads(json.dumps(summary))
        orig_summary = summary
        plain, red_summary, red_data, hits = self._scan_secrets(summary, data)
        if hits:
            summary, line_data, derived = red_summary, red_data, red_data
        else:
            line_data, derived = data, plain

        prep = None
        if hits:
            # Another process may have made the install key since this store was opened.
            if self._sealer is not None and not self._sealer.known_kid and self._conn is not None:
                self._sealer.known_kid = self._read_install_key_id()
            # The wrap (key locks, fsync) happens off the event loop and BEFORE the
            # archive write lock: a record that waits for a key lock must not make
            # plain records wait behind it. Records are ordered by the write lock as
            # before, so seq order is the order in which records reach it. The seq is
            # not known yet; the spans are encrypted after it is, because the seq is
            # bound into them.
            try:
                prep = await asyncio.to_thread(self._seal_prepare, hits)
            except RuntimeError:
                # The executor is shut down (interpreter exit, loop teardown): wrap
                # inline rather than lose the turn; if that fails too the secret is
                # redacted (_seal_prepare never raises).
                prep = self._seal_prepare(hits)

        async with self._write_lock:
            if self._conn is None:
                raise RuntimeError("ArchiveStore is not initialised")
            if self._conn.in_transaction:
                # Master's record() committed whatever was pending; keep that
                # rather than failing BEGIN with "within a transaction". Checked
                # after the await: another coroutine may have opened one meanwhile.
                self._conn.commit()
            self._conn.execute("BEGIN IMMEDIATE")
            seq = 0
            raw_written = False
            try:
                seq = self._allocate_seq()
                extra = {}
                if hits:
                    extra = self._seal_finish(
                        prep, hits, red_summary, red_data, orig_summary, plain, seq=seq, event_type=event_type,
                        agent_name=agent_name, app_id=app_id, project=project, ts=ts,
                    )

                event = {
                    "seq": seq,
                    "timestamp": ts,
                    "event_type": event_type,
                    "agent_name": agent_name,
                    "app_id": app_id,
                    "project": project,
                    "summary": summary,
                    "data": line_data,
                }
                event.update(extra)

                hook = None
                if event_type == EVENT_A2A:
                    # Before the raw line: an error here leaves nothing behind.
                    hook = a2a_hook if a2a_hook is not None else a2a_delivery.OtherEventHook()
                    hook.before(
                        self._conn, data=plain, redacted=lambda: _redact_leaves(derived),
                        sender=agent_name, thread=app_id, message_id=seq,
                    )

                # Write to JSONL
                f, file_path = self._ensure_file(ts)
                line = json.dumps(event, default=str)
                # Append a per-entry SHA-256 content hash so bit-rot and truncated
                # writes are detectable later with verify_entry() / verify_day().
                # The checksum covers the serialised event line (excluding the
                # newline), stored as a separate ``sha256`` key so readers that
                # don't know about checksums can ignore it transparently.
                event["sha256"] = hashlib.sha256(line.encode()).hexdigest()
                line = json.dumps(event, default=str)
                f.write(line + "\n")
                # Once write() returns the line may reach the file even if the
                # flush fails: never hand this seq out again, here or elsewhere.
                raw_written = True
                self._seq_counter = max(self._seq_counter, seq)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError as exc:
                    enotsup = getattr(errno, "ENOTSUP", None)
                    skip_errnos = (errno.EINVAL, enotsup) if enotsup is not None else (errno.EINVAL,)
                    if exc.errno not in skip_errnos:
                        self._line_counts.pop(file_path, None)
                        raise
                    logger.warning(
                        "fsync refused on %s (errno %s); archive write not durable",
                        file_path,
                        exc.errno,
                    )

                # Count lines for line_number. Track in memory rather than re-reading
                # the whole daily JSONL on every write: seed from disk the first time
                # we see a path (handles daily rollover -> fresh path), then increment.
                if file_path not in self._line_counts:
                    try:
                        with open(file_path, "r", encoding="utf-8") as existing:
                            self._line_counts[file_path] = sum(1 for _ in existing)
                    except FileNotFoundError:
                        self._line_counts[file_path] = 0
                else:
                    self._line_counts[file_path] += 1
                line_count = self._line_counts[file_path]

                # The index and FTS copy is scanned once more on its way in:
                # whatever the sealing step did, no secret can reach a derived view.
                derived = _redact_leaves(derived)

                # Index for fast lookup with the assigned id, never lastrowid.
                self._conn.execute(
                    """INSERT INTO archive_index
                       (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        seq,
                        ts,
                        _escape_surrogates(event_type),
                        _escape_surrogates(agent_name),
                        _escape_surrogates(app_id),
                        _escape_surrogates(project),
                        _escape_surrogates(summary),
                        file_path,
                        line_count,
                        json.dumps(derived, default=str),
                    ),
                )

                # Index in FTS for full-text search
                # Build searchable content from data fields (use fully redacted derived)
                content_text = _fts_content(event_type, _escape_surrogates(summary), derived)
                if content_text.strip():
                    self._conn.execute(
                        "INSERT INTO archive_fts (rowid, summary, content) VALUES (?, ?, ?)",
                        (seq, _escape_surrogates(summary), content_text),
                    )

                if hook is not None:
                    hook.after(self._conn, message_id=seq, ts=ts)

                # Counter and legacy-map watermark move in the same transaction
                # as the row, so they can never disagree with the index.
                self._raise_setting_to("archive_seq_counter", seq)
                # The watermark may only pass a row when no earlier legacy row
                # is still waiting for a map entry.
                move_watermark = self._read_int_setting(self.LEGACY_MAP_PENDING_KEY) == 0
                if move_watermark:
                    self._raise_setting_to(self.LEGACY_MAP_WATERMARK_KEY, seq)

                if hits and prep is not None:
                    self._store_install_key_id()
                self._conn.commit()
                if event_type == EVENT_A2A:
                    self.a2a_written.bump()
            except BaseException:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                if raw_written:
                    self._burn_seq(seq)
                raise
            if move_watermark and seq > self._legacy_map_watermark:
                self._legacy_map_watermark = seq
            if extra.get("sealing") == "unavailable" or extra.get("seal", {}).get("lost"):
                self._count_redaction(ts)
        if hits:
            self._drain_if_due()
        return seq

    async def a2a_transaction(self, work):
        """Run ``work(conn)`` as one write transaction and return its result.

        For the delivery tables of the bus. Takes the same lock as :meth:`record`;
        on an exception nothing is written.
        """
        async with self._write_lock:
            if self._conn is None:
                raise RuntimeError("ArchiveStore is not initialised")
            if self._conn.in_transaction:
                self._conn.commit()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                result = work(self._conn)
                self._conn.commit()
                return result
            except BaseException:
                self._conn.rollback()
                raise

    async def a2a_fill_gap(self, threads) -> None:
        """Make the delivery rows of messages an older taOSmd wrote without them."""
        if a2a_delivery.held_revision(self._conn) is not None and a2a_delivery.has_gap(self._conn):
            await self.a2a_transaction(lambda conn: a2a_delivery.fill_gap(conn, threads))

    @property
    def _write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._write_locks.get(loop)
        if lock is None:
            lock = self._write_locks[loop] = asyncio.Lock()
        return lock

    # ------------------------------------------------------------------
    # Sealed secrets
    # ------------------------------------------------------------------

    INSTALL_KEY_ID_KEY = "sealing_install_key_id"

    def _read_install_key_id(self) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM archive_settings WHERE key = ?", (self.INSTALL_KEY_ID_KEY,)
        ).fetchone()
        return str(row[0]) if row and row[0] else None

    def _store_install_key_id(self) -> None:
        """Note the install key on the open transaction, once. The first one stays."""
        kid = self._sealer.sealing_kid() if self._sealer is not None else None
        if kid is None or self._sealer.known_kid:
            return
        self._conn.execute(
            "INSERT INTO archive_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            (self.INSTALL_KEY_ID_KEY, kid),
        )

    def _remember_install_key(self) -> None:
        """``_store_install_key_id`` outside a record. Never raises."""
        if self._conn is None or self._sealer is None or self._sealer.known_kid or self._conn.in_transaction:
            return
        try:
            self._store_install_key_id()
            self._conn.commit()
            self._sealer.known_kid = self._read_install_key_id()
        except sqlite3.Error as exc:
            logger.warning("could not note the install key id (%s); tried again later", type(exc).__name__)
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass

    async def accept_install_key(self) -> str | None:
        """Give up the install key this store sealed with, and go on with another.

        For one case only: the old install key is gone for good, all of ``keys/`` or only
        the key files. Secrets sealed with it can then never be opened. The key now in
        ``keys/`` is used; without one that works, the next secret makes a new key. Old
        key files and logs that are in the way are renamed to ``*.given-up``, not deleted.
        Returns the id that was given up, or None when the key works and nothing was done.
        Python API only.
        """
        async with self._write_lock:
            if self._conn is None:
                raise RuntimeError("ArchiveStore is not initialised")
            old = self._read_install_key_id()
            # Files first: if this stops half way the id still blocks a new key, and a
            # second call finishes the job.
            if not await asyncio.to_thread(self._sealer.give_up_key):
                return None
            self._conn.execute("DELETE FROM archive_settings WHERE key = ?", (self.INSTALL_KEY_ID_KEY,))
            self._conn.commit()
            self._sealer.known_kid = None
        await asyncio.to_thread(self._sealer.reopen)
        return old

    SEALING_REDACTED_KEY = "sealing_redacted_total"
    SEALING_REDACTED_AT_KEY = "sealing_redacted_last_at"

    def _count_redaction(self, ts: float) -> None:
        """Count a record whose secret was blanked for good. Never raises.

        Runs after the record is committed, so a counter that cannot be written
        never costs the turn.
        """
        keywrap.note_redaction()
        try:
            self._conn.execute(
                """INSERT INTO archive_settings (key, value) VALUES (?, '1')
                   ON CONFLICT(key) DO UPDATE SET
                       value = CAST(CAST(archive_settings.value AS INTEGER) + 1 AS TEXT)""",
                (self.SEALING_REDACTED_KEY,),
            )
            self._conn.execute(
                """INSERT INTO archive_settings (key, value) VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                (self.SEALING_REDACTED_AT_KEY, repr(float(ts))),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            logger.warning("could not count a redacted secret (%s); the record is saved", type(exc).__name__)
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass

    def sealing_summary(self) -> dict:
        """Counts and times for the stats route: no names, paths or text.

        ``redacted_total`` counts records in which a secret was blanked for good
        and, with ``last_redacted_at``, outlives a restart. ``waiting_for_rewrap``
        is None when the key logs cannot be listed. ``unsynced_key_dirs`` is not 0
        after a directory sync failed and until a later one works.
        """
        row = self._conn.execute(
            "SELECT value FROM archive_settings WHERE key = ?", (self.SEALING_REDACTED_AT_KEY,)
        ).fetchone()
        try:
            last = float(row[0]) if row else None
        except (TypeError, ValueError):
            last = None
        status = self.sealing_status()
        return {
            "state": status["state"],
            "redacted_total": self._read_int_setting(self.SEALING_REDACTED_KEY),
            "last_redacted_at": last,
            "waiting_for_rewrap": status["spooled_entries"],
            "unsynced_key_dirs": status.get("unsynced_key_dirs", 0),
        }

    def sealing_status(self) -> dict:
        """Sealing state for logs, probes and authenticated routes.

        ``{"state", "reason", "message", "fix", "counts", "spooled_entries",
        "reveal"}``. The unauthenticated /health route shows the ``state`` enum
        only; reason, counts and texts stay here.
        """
        if self._sealer is None:
            text, fix = keywrap.describe("sealing_error")
            return {"state": "unavailable", "reason": "sealing_error", "message": text, "fix": fix,
                    "counts": {"hybrid": 0, "spooled": 0, "redacted": 0, "lock_waits": 0, "lock_redacted": 0}, "spooled_entries": 0,
                    "reveal": False}
        return self._sealer.status()

    async def rewrap_spool(self, budget: float | None = None) -> dict:
        """Move spooled data keys to hybrid wraps once those work (see keywrap.Sealer).

        Runs off the event loop in bounded batches and takes no archive lock: it
        only touches key files, under the keywrap file locks, so records are not
        stalled by it. With ``budget`` (seconds) it stops after the batch that
        crosses the deadline; the report then says ``complete: False`` and what is
        left stays on disk.
        """
        report = {"rewrapped": 0, "kept": 0, "failed": 0, "files_removed": 0, "complete": True}
        sealer = self._sealer
        if sealer is None:
            return report
        deadline = None if budget is None else time.monotonic() + budget
        it = sealer.rewrap_iter()
        while not self._closing:
            if deadline is None:
                step = await asyncio.to_thread(sealer.rewrap_step, it)
            else:
                if time.monotonic() >= deadline:
                    report["complete"] = False
                    return report
                left = deadline - time.monotonic() + self.STEP_GRACE_SECONDS
                try:
                    step = await asyncio.wait_for(asyncio.to_thread(sealer.rewrap_step, it, left), left)
                except (asyncio.TimeoutError, keywrap.LockTimeout):
                    logger.warning("re-wrapping secret keys is stuck; the rest is left for the next open")
                    report["complete"] = False
                    return report
            if step is None:
                return report
            for k in ("rewrapped", "kept", "failed", "files_removed"):
                report[k] += step.get(k, 0)
        report["complete"] = False
        return report

    async def reveal(self, event: dict) -> dict:
        """Return ``event`` with every sealed secret span decrypted.

        Python API only: no HTTP, MCP or bus route. Every readable or derived
        view (JSONL, archive_index.data_json, archive_fts, exports) keeps the
        redacted form; this is the only path that opens a key. Lines without
        ``enc_spans`` (written before sealing, or redacted because sealing was
        unavailable) come back unchanged: their redaction is permanent. The
        caller's dict is never mutated. All or nothing: a missing, extra or
        altered entry, an edited line, or a wrap that does not open raises;
        a format this build does not know raises UnsupportedFormat.
        """
        if not any(k in event for k in ("enc_spans", "seal", "enc_paths", "secret_schema")):
            return copy.deepcopy(event)
        if self._sealer is None:
            raise RuntimeError("ArchiveStore is not initialised")
        from .secret_spans import open_record

        sealer = self._sealer
        return await asyncio.to_thread(open_record, event, sealer.get_dek)

    # ------------------------------------------------------------------
    # Record sequence: stable ids across index rebuilds
    # ------------------------------------------------------------------

    def _read_int_setting(self, key: str) -> int:
        row = self._conn.execute(
            "SELECT value FROM archive_settings WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return 0

    def _raise_setting_to(self, key: str, value: int) -> None:
        """Set an integer setting to max(current, value). Never lowers it."""
        self._conn.execute(
            """INSERT INTO archive_settings (key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value = CAST(
                   MAX(CAST(archive_settings.value AS INTEGER),
                       CAST(excluded.value AS INTEGER)) AS TEXT)""",
            (key, str(int(value))),
        )

    def _allocate_seq(self) -> int:
        """Next record id: above the persisted counter, MAX(index id) and every
        seq this instance has put on disk. Call inside BEGIN IMMEDIATE.

        MAX(id) matters when older code wrote rows to the same directory (it
        never touches the counter), or when the counter was lost.
        """
        current = self._read_int_setting("archive_seq_counter")
        max_id = self._conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM archive_index"
        ).fetchone()[0]
        return max(current, int(max_id or 0), self._seq_counter) + 1

    def _burn_seq(self, seq: int) -> None:
        """Best effort: after a failure that left a raw line carrying ``seq``,
        persist the counter so no writer (this process or another) reuses it.

        If this also fails (for example the database is unwritable) the orphan
        line stays; rebuild() copes with a repeated seq by giving the later
        line a fresh id.
        """
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            self._raise_setting_to("archive_seq_counter", seq)
            self._conn.commit()
        except Exception:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass

    def _seed_seq_counter(self) -> None:
        """Start the in-memory sequence floor above every id already in use.

        Cost on open: O(1) when the counter setting or the index has rows (two
        indexed reads plus a read of the tail of the newest raw file, to catch
        a line whose index row was lost). Only a directory with neither a
        counter nor index rows (a fresh dir, or an index that was deleted)
        scans every raw file, once; the result is persisted so the next open
        does not scan again.
        """
        setting = self._read_int_setting("archive_seq_counter")
        max_id = self._conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM archive_index"
        ).fetchone()[0]
        max_id = int(max_id or 0)
        if setting == 0 and max_id == 0:
            counter = self._max_seq_in_files()
            if counter > 0:
                self._raise_setting_to("archive_seq_counter", counter)
                self._conn.commit()
        else:
            counter = max(setting, max_id, self._max_seq_in_tail())
        # Ids recorded for legacy lines must never be handed out again, even
        # when the index (and the counter stored in it) is gone.
        self._seq_counter = max(counter, self._legacy_map_max())

    def _legacy_map_max(self) -> int:
        """Highest id the legacy-id-map knows, without reading all of it.

        Every extension appends a ``{"max_id": N}`` marker holding the running
        maximum, so the last marker in the file's tail answers it. A map with
        no marker (written before markers existed) is read in full once.
        """
        path = self._legacy_map_path()
        try:
            size = path.stat().st_size
        except OSError:
            return 0
        best = 0
        try:
            with open(path, "rb") as fh:
                fh.seek(max(0, size - 65536))
                tail = fh.read().split(b"\n")
            for raw in reversed(tail):
                try:
                    entry = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(entry, dict) and "max_id" in entry:
                    return max(best, int(entry["max_id"]))
        except (OSError, ValueError, TypeError):
            pass
        try:
            return max(self._load_legacy_map().values(), default=0)
        except OSError:
            return best

    def _max_seq_in_tail(self, max_bytes: int = 4 << 20) -> int:
        """Highest ``seq`` in the last ``max_bytes`` of the newest raw file."""
        newest = None
        for path in self._rglob("*.jsonl*"):
            if not path.name.endswith((".jsonl", ".jsonl.gz")):
                continue
            if newest is None or str(path) > str(newest):
                newest = path
        if newest is None:
            return 0
        try:
            if newest.suffix == ".gz":
                lines = [ln.encode("utf-8") for ln in self._read_archive_lines(newest)]
            else:
                with open(newest, "rb") as fh:
                    fh.seek(0, os.SEEK_END)
                    size = fh.tell()
                    fh.seek(max(0, size - max_bytes))
                    # The first piece may be cut mid-line; a fragment is never
                    # a JSON object, so the parse below skips it.
                    lines = fh.read().split(b"\n")
        except OSError:
            return 0
        best = 0
        for raw in lines:
            best = max(best, _record_seq(_parse_record(raw) or {}) or 0)
        return best

    def _max_seq_in_files(self) -> int:
        """Highest ``seq`` stored in any raw .jsonl or .jsonl.gz file."""
        max_seq = 0
        for path in self._iter_archive_files():
            try:
                lines = self._read_archive_lines(path)
            except OSError:
                continue
            for line in lines:
                max_seq = max(max_seq, _record_seq(_parse_record(line) or {}) or 0)
        return max_seq

    def _is_keys_path(self, path: Path) -> bool:
        """True for a wrap log or spool key (never archive data); nothing else is skipped."""
        p = os.path.abspath(path)
        return p.startswith(self._keys_skip) and _WRAP_LOG_NAME.fullmatch(os.path.basename(p)) is not None

    def _rglob(self, pattern: str):
        """rglob over the archive dir, skipping any keys directory."""
        return [p for p in self._archive_dir.rglob(pattern) if not self._is_keys_path(p)]

    def _iter_archive_files(self) -> list[Path]:
        """Every raw archive file (.jsonl and .jsonl.gz), oldest-first by path."""
        files = (
            list(self._rglob("*.jsonl"))
            + list(self._rglob("*.jsonl.gz"))
        )
        # A compress that was interrupted (or whose .gz failed verification)
        # leaves both DD.jsonl and DD.jsonl.gz; the plain file is the source.
        files = [
            p for p in files
            if not (p.name.endswith(".gz") and p.with_suffix("").exists())
        ]
        return sorted(files, key=lambda path: str(path))

    @staticmethod
    def _index_name(path: Path | str) -> str:
        """The name the index uses for a raw file: always the .jsonl form.

        compress_old_files() turns DD.jsonl into DD.jsonl.gz without touching
        index rows, so legacy-map identities and rebuilt rows use the .jsonl
        name regardless of which form is on disk.
        """
        name = str(path)
        return name[:-3] if name.endswith(".gz") else name

    def _read_archive_lines(self, path: Path) -> list[str]:
        """Read all lines of a raw archive file, transparently decompressing .gz."""
        if path.suffix == ".gz":
            # A truncated or corrupt .gz must not stop the store from opening
            # or a rebuild from indexing the lines before the damage.
            lines: list[str] = []
            try:
                with gzip.open(path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        lines.append(line)
            except (gzip.BadGzipFile, EOFError, zlib.error, UnicodeDecodeError) as exc:
                if str(path) not in self._warned_files:
                    self._warned_files.add(str(path))
                    logger.warning(
                        "damaged archive file %s (%s); using the %d lines before the damage",
                        path, exc.__class__.__name__, len(lines),
                    )
            return lines
        with open(path, "r", encoding="utf-8") as fh:
            return fh.readlines()

    def _archive_file_for(self, file_path: str) -> Path | None:
        """Resolve an index file_path to the raw file on disk (.jsonl or .jsonl.gz)."""
        path = Path(file_path)
        if path.exists():
            return path
        gz_path = path.parent / (path.name + ".gz")
        if gz_path.exists():
            return gz_path
        return None

    # ------------------------------------------------------------------
    # Legacy id map: automatic, idempotent, append-only
    # ------------------------------------------------------------------

    LEGACY_ID_MAP = "legacy-id-map"
    LEGACY_MAP_WATERMARK_KEY = "legacy_id_map_watermark"
    # Lowest index id whose raw file could not be read in the last pass (0 =
    # none). While it is set the watermark stays below it.
    LEGACY_MAP_PENDING_KEY = "legacy_id_map_pending"
    # Set once a full pass has run under this rule.
    LEGACY_MAP_AUDITED_KEY = "legacy_id_map_audited"
    # Highest row id whose agent message text is known to be in the search index.
    FTS_BODY_KEY = "fts_bus_body_upto"
    FTS_BODY_STEP = 1000

    def _legacy_map_path(self) -> Path:
        return self._archive_dir / self.LEGACY_ID_MAP

    def _load_legacy_map(self) -> dict[tuple[str, int, str], int]:
        """Load the legacy-id-map sidecar, identity -> id.

        Later entries override earlier ones; the file is append-only and never
        truncated.
        """
        return {key: row_id for key, (row_id, _) in self._load_legacy_entries().items()}

    def _load_legacy_entries(self) -> dict[tuple[str, int, str], tuple[int, str]]:
        """The sidecar as identity -> (id, record digest).

        The digest is "" in entries written before it was stored.
        """
        mapping: dict[tuple[str, int, str], tuple[int, str]] = {}
        path = self._legacy_map_path()
        if not path.exists():
            return mapping
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    mapping[
                        (
                            self._index_name(entry["file_path"]),
                            int(entry["line_number"]),
                            entry.get("sha256") or "",
                        )
                    ] = (int(entry["id"]), str(entry.get("digest") or ""))
                except (json.JSONDecodeError, TypeError, KeyError, ValueError):
                    continue
        return mapping

    def _load_legacy_map_watermark(self) -> None:
        self._legacy_map_watermark = self._read_int_setting(self.LEGACY_MAP_WATERMARK_KEY)

    def _extend_legacy_map(self, only_above_watermark: bool) -> int:
        """Append map entries for index rows whose raw line does not give their id.

        That is a line with no ``seq``, or one whose ``seq`` went to another line
        with the same value, so its row got a different id.

        A row is only believed about a line it was made from (_place_rows). A
        row that points at another record's line is damage a rebuild repairs,
        and must not be written down as that record's id.

        With ``only_above_watermark`` (the init path) only rows above the
        stored watermark are looked at, so a reopen costs one indexed query
        when nothing is new. Otherwise every index row is checked (rebuild and
        freeze), skipping identities already in the map, so repeats add nothing.
        The sidecar is append-only, fsynced, and raw files are only read.
        Returns the number of entries appended.
        """
        if only_above_watermark:
            rows = self._conn.execute(
                "SELECT * FROM archive_index WHERE id > ? ORDER BY file_path, line_number",
                (self._legacy_map_watermark,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM archive_index ORDER BY file_path, line_number"
            ).fetchall()
        # Rows above a held-back watermark may already be mapped (only an
        # unreadable one blocked it); skip those so reopens never re-append.
        known = self._load_legacy_entries() if rows else {}
        # Rows whose raw file could not be read or stat'ed (an OSError). They
        # get no map entry and hold the watermark back until a later pass can
        # read them. A file that is simply gone, or a row whose record is not in
        # its file, is a stable state and is skipped without blocking.
        pending: list[int] = []
        entries: list[str] = []
        by_file: dict[str, list[sqlite3.Row]] = {}
        for row in rows:
            by_file.setdefault(row["file_path"], []).append(row)
        to_map: list[tuple[str, int, int, dict]] = []
        for file_path, file_rows in by_file.items():
            try:
                archive_path = self._archive_file_for(file_path)
                lines = self._read_archive_lines(archive_path) if archive_path else []
            except (OSError, UnicodeDecodeError):
                pending.extend(row["id"] for row in file_rows)
                continue
            name = self._index_name(file_path)
            for row_id, (ln, record) in self._place_rows(file_rows, lines).items():
                to_map.append((name, ln, row_id, record))
        for name, ln, row_id, record in to_map:
            if _record_seq(record) == row_id:
                # A line whose seq is its row id is already uniquely identified
                # by that seq; a rebuild would give it the same id, so there is
                # nothing to remember for it.
                continue
            sha256 = _record_sha(record)
            digest = self._record_digest(record)
            known_id, known_digest = known.get((name, ln, sha256), (None, ""))
            if known_id == row_id and (known_digest or sha256):
                # An old entry with neither hash is written once more, with the
                # digest: nothing else could prove it after a move.
                continue
            entries.append(
                json.dumps(
                    {"file_path": name, "line_number": ln, "sha256": sha256, "digest": digest, "id": row_id},
                    default=str,
                )
            )
        appended = len(entries)
        if pending:
            logger.warning(
                "legacy id map: %d index rows point at archive files that could not be read; "
                "they stay unmapped and are retried on the next open",
                len(pending),
            )
        self._legacy_unreadable = len(pending)
        if entries:
            path = self._legacy_map_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            batch_max = max(r["id"] for r in rows)
            entries.append(json.dumps({"max_id": max(batch_max, self._legacy_map_max())}))
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("\n".join(entries) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        scanned_above = self._legacy_map_watermark
        pending_min = min(pending) if pending else 0
        top = max((row["id"] for row in rows), default=0)
        try:
            if pending:
                # Never past an unmapped row; a full pass may lower it.
                new_mark = pending_min - 1
                self._conn.execute(
                    """INSERT INTO archive_settings (key, value) VALUES (?, ?)
                       ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                    (self.LEGACY_MAP_WATERMARK_KEY, str(new_mark)),
                )
            elif top > self._legacy_map_watermark:
                new_mark = top
                self._raise_setting_to(self.LEGACY_MAP_WATERMARK_KEY, top)
            else:
                new_mark = self._legacy_map_watermark
            # A pass that started above a pending row (another process marked
            # it after this one read its watermark) never looked at that row,
            # so it must neither clear the marker nor move the watermark.
            stored = self._read_int_setting(self.LEGACY_MAP_PENDING_KEY)
            if only_above_watermark and 0 < stored <= scanned_above:
                pending_min = stored
                new_mark = stored - 1
                self._conn.execute(
                    """INSERT INTO archive_settings (key, value) VALUES (?, ?)
                       ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                    (self.LEGACY_MAP_WATERMARK_KEY, str(new_mark)),
                )
            elif stored != pending_min:
                self._conn.execute(
                    """INSERT INTO archive_settings (key, value) VALUES (?, ?)
                       ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                    (self.LEGACY_MAP_PENDING_KEY, str(pending_min)),
                )
            self._conn.commit()
        except BaseException:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
            raise
        self._legacy_map_watermark = new_mark
        return appended

    async def freeze_legacy_id_map(self) -> int:
        """Append map entries for every index row that is still unmapped.

        Not needed any more: the map is built automatically on open and again
        at the start of rebuild(). Kept so existing callers keep working.
        Returns entries appended.
        """
        if self._conn is None:
            raise RuntimeError("ArchiveStore is not initialised")
        async with self._write_lock:
            return self._extend_legacy_map(only_above_watermark=False)

    # ------------------------------------------------------------------
    # Index rebuild from the raw files
    # ------------------------------------------------------------------

    @staticmethod
    def _record_digest(record: dict) -> str:
        return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()

    def _same_relative(self, file_path: str, by_relative: dict[tuple[str, ...], Path]) -> Path | None:
        """The scanned file at the same path below the archive directory, if any."""
        parts = Path(self._index_name(file_path)).parts
        return next((by_relative[parts[i:]] for i in range(len(parts)) if parts[i:] in by_relative), None)

    @classmethod
    def _same_value(cls, stored: Any, value: Any) -> bool:
        """Equal, allowing for text an older version redacted and this one does not."""
        if stored == value or (stored != stored and value != value):  # NaN
            return True
        if isinstance(stored, dict) and isinstance(value, dict):
            return stored.keys() == value.keys() and all(cls._same_value(stored[k], value[k]) for k in value)
        if isinstance(stored, list) and isinstance(value, list):
            return len(stored) == len(value) and all(map(cls._same_value, stored, value))
        if not isinstance(stored, str) or not isinstance(value, str) or "[REDACTED:" not in stored:
            return False
        first, *rest = re.split(r"\[REDACTED:\w+\]", stored)
        if not rest or not value.startswith(first):
            return False
        at = len(first)
        for part in rest[:-1]:
            at = value.find(part, at)
            if at < 0:
                return False
            at += len(part)
        return value.endswith(rest[-1]) and len(value) - len(rest[-1]) >= at

    @classmethod
    def _row_is_record(cls, row: sqlite3.Row, record: dict) -> bool:
        """True when an index row was made from this raw record.

        Every header field must agree, and every field of the record's data must
        be in the row with the same value. The row may hold more: migrations add
        fields to the index and never touch the raw line.
        """
        try:
            if row["timestamp"] != _index_time(record.get("timestamp") or 0.0):
                return False
            if any((row[key] or "") != _index_text(record.get(key) or "") for key in ("event_type", "summary")):
                return False
            if any(row[key] != _index_text(record.get(key)) for key in ("agent_name", "app_id", "project")):
                return False
        except _NotIndexable:
            return False
        try:
            stored = json.loads(row["data_json"] or "{}") or {}
        except (ValueError, TypeError, RecursionError):
            return False
        data = record.get("data") or {}
        if not isinstance(data, dict):
            return stored in (data, {})  # a rebuild stores {} for such data
        if not isinstance(stored, dict) or not stored.keys() >= data.keys():
            return False
        # Rows are redacted when written, or (older rows) not at all.
        try:
            return all(
                stored[key] == value or cls._same_value(_redact_leaves(stored[key]), _redact_leaves(value))
                for key, value in data.items()
            )
        except RecursionError:  # nested too deep to compare, or to index
            return False

    def _place_rows(self, rows: list[sqlite3.Row], lines: list[str]) -> dict[int, tuple[int, dict]]:
        """Row id -> (line number, record) for the rows of one file.

        Normally the line the row points at. If that line holds another record
        (two processes writing to one day file can count its lines differently),
        the one line in the file with the row's content, when there is exactly
        one. A row whose record cannot be found is left out.
        """
        placed: dict[int, tuple[int, dict]] = {}
        taken: set[int] = set()
        astray: list[sqlite3.Row] = []
        for row in rows:
            ln = row["line_number"]
            record = _parse_record(lines[ln - 1]) if 1 <= ln <= len(lines) else None
            if record is not None and ln not in taken and self._row_is_record(row, record):
                placed[row["id"]] = (ln, record)
                taken.add(ln)
            else:
                astray.append(row)
        if not astray or not lines:
            return placed
        by_time: dict[str, list[tuple[int, dict]]] = {}
        wanted = {str(row["timestamp"]) for row in astray}
        for ln, line in enumerate(lines, start=1):
            record = _parse_record(line) if ln not in taken else None
            if record is not None:
                try:
                    key = str(_index_time(record.get("timestamp") or 0.0))
                except _NotIndexable:
                    continue
                if key in wanted:
                    by_time.setdefault(key, []).append((ln, record))
        claims: dict[int, list[tuple[int, dict]]] = {}
        for row in astray:
            found = [(ln, r) for ln, r in by_time.get(str(row["timestamp"]), []) if self._row_is_record(row, r)]
            if len(found) == 1:
                claims.setdefault(found[0][0], []).append((row["id"], found[0][1]))
        for ln, claimants in claims.items():
            if len(claimants) == 1:
                placed[claimants[0][0]] = (ln, claimants[0][1])
        return placed

    def _moved_entries(
        self, files: list[Path], entries: dict[tuple[str, int, str], tuple[int, str]]
    ) -> dict[tuple[str, int, str], int]:
        """Map entries written under another path, as identities of scanned lines.

        An entry counts only when the line at the same relative path and line
        number has the same content: the same record digest, or for an entry
        without one the same stored sha256. An old entry with neither proves
        nothing and is left out.
        """
        names = {self._index_name(p) for p in files}
        by_relative = {Path(self._index_name(p.relative_to(self._archive_dir))).parts: p for p in files}
        wanted: dict[Path, list[tuple[int, str, int, str]]] = {}
        for (name, ln, sha256), (row_id, digest) in entries.items():
            if name in names or not (digest or sha256):
                continue
            twin = self._same_relative(name, by_relative)
            if twin is not None:
                wanted.setdefault(twin, []).append((ln, sha256, row_id, digest))
        moved: dict[tuple[str, int, str], int] = {}
        for twin, items in wanted.items():
            lines = self._read_archive_lines(twin)
            for ln, sha256, row_id, digest in items:
                record = _parse_record(lines[ln - 1]) if 1 <= ln <= len(lines) else None
                if record is None or _record_sha(record) != sha256:
                    continue
                if digest and digest != self._record_digest(record):
                    continue
                moved[(self._index_name(twin), ln, sha256)] = row_id
        return moved

    def _read_index(
        self, files: list[Path]
    ) -> tuple[dict[tuple[str, int], int], dict[int, str], set[str]]:
        """What the index says about the raw lines: ``(ids, outside, loose)``.

        ``ids`` maps a scanned line (name, line number) to the id its row gives
        it, only for rows that were made from that line (_place_rows). A row can
        name a file that is not scanned: the same file reached through a symlink,
        or the file at the same relative path when the store was copied, moved or
        restored to another path. Its id then goes to the same record in the
        scanned file.

        ``outside`` and ``loose`` are the records in files that exist but are not
        scanned; a rebuild that loses one must refuse. ``outside`` maps row id to
        record digest; ``loose`` holds the digests of records whose row could not
        be tied to them. A row whose raw file or line is gone has nothing to
        compare and is dropped.
        """
        by_name = {self._index_name(p): p for p in files}
        by_real = {self._index_name(os.path.realpath(p)): p for p in files}
        by_relative = {Path(self._index_name(p.relative_to(self._archive_dir))).parts: p for p in files}
        ids: dict[tuple[str, int], int] = {}
        outside: dict[int, str] = {}
        loose: set[str] = set()
        paths = [r["file_path"] for r in self._conn.execute("SELECT DISTINCT file_path FROM archive_index")]
        for file_path in paths:
            rows = self._conn.execute("SELECT * FROM archive_index WHERE file_path = ?", (file_path,)).fetchall()
            twin = by_name.get(self._index_name(file_path))
            source = None
            if twin is None:
                source = self._archive_file_for(file_path)
                if source is not None:
                    twin = by_real.get(self._index_name(os.path.realpath(source)))
                twin = twin or self._same_relative(file_path, by_relative)
            twin_lines = self._read_archive_lines(twin) if twin is not None else []
            lines = self._read_archive_lines(source) if source is not None else twin_lines
            placed = self._place_rows(rows, lines)
            for row_id, (ln, record) in placed.items():
                if source is not None:
                    outside[row_id] = self._record_digest(record)
                    if ln > len(twin_lines) or twin_lines[ln - 1].strip() != lines[ln - 1].strip():
                        continue
                ids.setdefault((self._index_name(twin), ln), row_id)
            if source is not None:
                for row in rows:
                    ln = row["line_number"]
                    if row["id"] not in placed and 1 <= ln <= len(lines):
                        record = _parse_record(lines[ln - 1])
                        if record is not None:
                            loose.add(self._record_digest(record))
        return ids, outside, loose

    def _read_index_only_fields(self) -> dict[int, tuple[float, dict]]:
        """``{row id: (timestamp, fields)}`` of agent messages: what
        :meth:`update_event_data_json` wrote and no raw line has to have."""
        found = {}
        for row_id, timestamp, data_json in self._conn.execute(
            "SELECT id, timestamp, data_json FROM archive_index WHERE event_type = ?", (EVENT_A2A,)
        ):
            try:
                data = json.loads(data_json)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            fields = {}
            if isinstance(data.get("acked_by"), list) and data["acked_by"]:
                fields["acked_by"] = data["acked_by"]
            if isinstance(data.get("kind"), str) and data["kind"]:
                fields["kind"] = data["kind"]
            if fields:
                found[row_id] = (timestamp, fields)
        return found

    async def rebuild(self) -> dict[str, int]:
        """Rebuild ``archive_index`` and ``archive_fts`` from the raw files.

        Row ids come from the ``seq`` stored in each JSONL line, so a rebuild
        never renumbers records. Legacy lines without ``seq`` take the id
        recorded for them in the append-only ``legacy-id-map`` sidecar
        (identity: file path + line number + the line's SHA-256), which the
        store builds by itself (see init). If the archive directory was moved or
        restored to another path, the path below it is compared instead, and the
        id is kept only when the record is the same. Legacy lines the map does not know,
        and a line whose seq or mapped id is already taken by another line,
        get fresh ids ABOVE every id in use. Raw .jsonl and .jsonl.gz files are
        only ever read, never rewritten.

        It takes the same write lock as record(), and the delete and reinsert
        run in one transaction, so a failure part way leaves the old index
        exactly as it was.

        Only files under the archive directory are scanned. Index rows can point
        at files outside it (the store was copied, or is opened through a
        symlink). Such a row keeps its id when the same line is in a scanned
        file. If any of their records would not come back, rebuild refuses,
        names the count and leaves the index as it was.

        Who acknowledged an agent message, and a ``kind`` a migration gave an
        old one, are only in the index. They are carried over to the same
        message (same id and time), unless the raw line has a value of its own.

        Returns ``{"indexed": N, "legacy": M}``; ``legacy`` counts lines that
        carry no seq.
        """
        if self._conn is None:
            raise RuntimeError("ArchiveStore is not initialised")
        async with self._write_lock:
            if self._conn.in_transaction:
                self._conn.commit()
            # Make sure every row the old index knows about is in the map
            # before the index is thrown away (no-op when already mapped).
            self._extend_legacy_map(only_above_watermark=False)
            if self._legacy_unreadable:
                raise RuntimeError(
                    f"rebuild refused: {self._legacy_unreadable} index rows point at archive "
                    "files that cannot be read right now, so their ids cannot be kept. "
                    "Nothing was changed; make the files readable and run it again."
                )
            entries = self._load_legacy_entries()
            files = self._iter_archive_files()
            # Who says which id a line has, in this order: the index row made
            # from that line, the current map, entries written under an old path.
            index_ids, outside, loose = self._read_index(files)
            owners = {row_id: position for position, row_id in index_ids.items()}
            names = {self._index_name(p) for p in files}
            # An id that already has a place here is not moved by an old entry.
            placed = set(owners) | {row_id for key, (row_id, _) in entries.items() if key[0] in names}
            moved = {key: i for key, i in self._moved_entries(files, entries).items() if i not in placed}

            def parsed_lines(path: Path):
                for line_number, line in enumerate(self._read_archive_lines(path), start=1):
                    record = _parse_record(line)
                    if record is not None:
                        yield line_number, record

            def known_id(file_path: str, line_number: int, record: dict) -> int | None:
                row_id = index_ids.get((file_path, line_number))
                if row_id is not None:
                    return row_id
                identity = (file_path, line_number, _record_sha(record))
                row_id, digest = entries.get(identity, (None, ""))
                if (
                    row_id is not None
                    and row_id not in owners  # the index gives it to another line
                    and (not digest or digest == self._record_digest(record))
                ):
                    return row_id
                return moved.get(identity)

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Pass 1: the highest id in use anywhere.
                top = max(
                    self._seq_counter,
                    self._read_int_setting("archive_seq_counter"),
                    int(self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM archive_index").fetchone()[0] or 0),
                    max((row_id for row_id, _ in entries.values()), default=0),
                )
                for path in files:
                    for _, record in parsed_lines(path):
                        top = max(top, _record_seq(record) or 0)

                rows_complete = not a2a_delivery.has_gap(self._conn)
                index_only = self._read_index_only_fields()
                self._conn.execute("DELETE FROM archive_index")
                self._conn.execute("DELETE FROM archive_fts")

                # Pass 2: stored seqs first, then mapped legacy ids, then fresh.
                # Legacy lines are deferred so a mapped id can never be taken
                # by an unmapped line that happens to sort earlier.
                assigned: set[int] = set()
                fresh = top
                indexed = legacy = skipped = 0
                deferred: list[tuple[str, int, dict]] = []

                def insert(row_id: int, record: dict, file_path: str, line_number: int) -> bool:
                    """Index one record; False, with nothing written, when a value cannot be stored.

                    Every value is made ready before the first INSERT, so a
                    database error here is a real one and stops the rebuild.
                    """
                    try:
                        header = (
                            _index_time(record.get("timestamp") or 0.0),
                            _index_text(record.get("event_type") or ""),
                            *(_index_text(record.get(key)) for key in ("agent_name", "app_id", "project")),
                        )
                        summary = _index_text(record.get("summary") or "")
                        derived = _redact_leaves(
                            json.loads(json.dumps(record.get("data") or {}, default=str))
                        )
                        if not isinstance(derived, dict):
                            derived = {}
                        kept_time, kept = index_only.get(row_id, (None, {}))
                        if header[:2] == (kept_time, EVENT_A2A):
                            derived.update({k: v for k, v in kept.items() if not derived.get(k)})
                        data_json = json.dumps(derived, default=str)
                        digest = self._record_digest(record) if row_id in outside or loose else None
                    except (_NotIndexable, RecursionError):
                        return False
                    content_text = _fts_content(header[1], summary, derived)
                    self._conn.execute(
                        """INSERT INTO archive_index
                           (id, timestamp, event_type, agent_name, app_id, project, summary, file_path, line_number, data_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (row_id, *header, summary, file_path, line_number, data_json),
                    )
                    if content_text.strip():
                        self._conn.execute(
                            "INSERT INTO archive_fts (rowid, summary, content) VALUES (?, ?, ?)",
                            (row_id, summary, content_text),
                        )
                    # Only now is the record safe: tick it off.
                    if digest is not None:
                        if outside.get(row_id) == digest:
                            del outside[row_id]
                        loose.discard(digest)
                    return True

                for path in files:
                    file_path = self._index_name(path)
                    for line_number, record in parsed_lines(path):
                        seq = _record_seq(record)
                        if seq is None:
                            legacy += 1
                            deferred.append((file_path, line_number, record))
                            continue
                        # A seq that two lines claim (an orphan line from a
                        # failed write whose seq was reused): the line the index
                        # gives it to keeps it.
                        owner = owners.get(seq)
                        if seq in assigned or (
                            owner != (file_path, line_number)
                            if owner is not None
                            else known_id(file_path, line_number, record) not in (None, seq)
                        ):
                            # Repeated seq and not the line the index kept, or a
                            # line the index (or, without a row, the map) gives
                            # another id.
                            deferred.append((file_path, line_number, record))
                            continue
                        assigned.add(seq)
                        # One bad line must not stop the rebuild: index what can
                        # be indexed, count the rest, leave the raw line alone.
                        if insert(seq, record, file_path, line_number):
                            indexed += 1
                        else:
                            skipped += 1

                for file_path, line_number, record in deferred:
                    row_id = known_id(file_path, line_number, record)
                    if row_id is None or row_id in assigned:
                        fresh += 1
                        row_id = fresh
                    assigned.add(row_id)
                    if insert(row_id, record, file_path, line_number):
                        indexed += 1
                    else:
                        skipped += 1

                if skipped:
                    logger.warning(
                        "rebuild skipped %d archive lines whose values the index cannot store "
                        "(for example a list as the agent name, or a huge integer); their raw lines "
                        "are untouched and every other line was indexed",
                        skipped,
                    )
                if outside or loose:
                    raise RuntimeError(
                        f"rebuild refused: {len(outside) + len(loose)} index rows point at files outside the "
                        "archive directory and their records are not in it. Nothing was changed; "
                        "copy those files into the archive directory and run it again."
                    )
                self._raise_setting_to("archive_seq_counter", max(top, fresh))
                if rows_complete:
                    # An old message that got a new id is not new mail.
                    a2a_delivery.skip_to_newest(self._conn)
                self._conn.commit()
            except BaseException:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                raise
            self._seq_counter = max(self._seq_counter, top, fresh)
            # Persist the ids just given to unmapped legacy lines so a later
            # rebuild gives them the same ones.
            self._extend_legacy_map(only_above_watermark=False)
            return {"indexed": indexed, "legacy": legacy}

    # ------------------------------------------------------------------
    # Full-text search
    # ------------------------------------------------------------------

    async def search_fts(
        self,
        query: str,
        limit: int = 20,
        *,
        agents: list[str] | None = None,
        project: str | None = None,
        event_type: str | None = None,
        app_ids: list[str] | None = None,
        since: float | None = None,
        without_app_ids: list[str] | None = None,
        without_ids: list[int] | None = None,
    ) -> list[dict]:
        """Full-text search across all archived content using FTS5.

        This is the key method for LongMemEval-style recall: it searches
        the raw verbatim text, not just extracted triples.

        ``agents`` and ``project`` keep only those agents' and that project's
        rows; a row without an agent (or project) passes, as in ``retrieve()``.
        The filter is part of the query, so ``limit`` counts only rows the
        caller may get. ``event_type``, ``app_ids`` and ``since`` (later than
        this time) narrow it further, ``without_app_ids`` and ``without_ids``
        leave rows out, also before ``limit``. Each row carries ``score``: the
        share of the query's different words found in it, 0 to 1, common words
        ("what", "the") and single letters not counted. It is worked out from the row alone, never
        from how often a word occurs elsewhere, so it tells nothing about
        rows of other agents.
        """
        scope, scope_params = _scope_clause(agents, project, "a.")
        if event_type is not None:
            scope += " AND a.event_type = ?"
            scope_params.append(event_type)
        if app_ids is not None:
            scope += f" AND a.app_id IN ({','.join('?' for _ in app_ids)})"
            scope_params.extend(app_ids)
        if since is not None:
            scope += " AND a.timestamp > ?"
            scope_params.append(since)
        # As one JSON value each: these lists have no fixed upper size.
        if without_app_ids:
            scope += " AND COALESCE(a.app_id, 'general') NOT IN (SELECT value FROM json_each(?))"
            scope_params.append(json.dumps(sorted(without_app_ids)))
        if without_ids:
            scope += " AND a.id NOT IN (SELECT value FROM json_each(?))"
            scope_params.append(json.dumps(sorted(without_ids)))
        try:
            match = _fts_match_query(query)
            if match is None:
                return []
            rows = self._conn.execute(
                f"""SELECT a.*, highlight(archive_fts, 1, '<b>', '</b>') as highlight
                   FROM archive_fts f
                   JOIN archive_index a ON a.id = f.rowid
                   WHERE archive_fts MATCH ?{scope}
                   ORDER BY bm25(archive_fts)
                   LIMIT ?""",
                (match, *scope_params, limit),
            ).fetchall()
            found = [dict(r) for r in rows]
        except Exception as e:
            # Fallback to LIKE search if FTS query syntax fails
            logger.debug("FTS MATCH failed for %r, falling back to LIKE search: %r", query, e)
            if (event_type is not None or app_ids is not None or since is not None
                    or without_app_ids or without_ids):
                return []  # the LIKE search cannot keep these limits
            rows = await self.query(search=query, limit=limit, agents=agents, project=project)
            terms = [t.strip('"') for t in (_fts_match_query(query) or "").split(" OR ")]
            for row in rows:
                words = set(re.findall(r"\w+", f"{row['summary']} {row['data_json']}".lower()))
                row["score"] = sum(t in words for t in terms) / len(terms)
            return rows
        try:
            self._add_word_scores(match, found)
        except Exception as e:  # the matches are good without it
            logger.warning("could not work out the scores of a word search: %s", type(e).__name__)
        return found

    def entry_version(self, agent: str, app_id: str, version: int) -> dict | None:
        """The archived row of one version of an entry, or None."""
        for row in self._conn.execute(
            "SELECT id, project, data_json FROM archive_index "
            "WHERE app_id = ? AND agent_name = ? AND event_type = ? ORDER BY id",
            (app_id, agent, EVENT_CONVERSATION),
        ):
            data = json.loads(row["data_json"])
            if data["metadata"]["version"] == version:
                return {"id": row["id"], "project": row["project"], "data": data}
        return None

    def outdated_entries(self, agent: str | None = None, app_id: str | None = None) -> Mapping[int, int]:
        """``{archive id: archive id of the newest version}`` of every entry row
        recall must not show: older versions, and the newest one of a removed
        entry. Worked out from the rows alone; the full answer is kept in memory
        and brought up to date at each call."""
        if agent is None and app_id is None:
            # Rows of an open transaction can still be taken back: never remember them.
            kept = _EntryRows() if self._conn.in_transaction else self._outdated
            return MappingProxyType(kept.read(self._conn))  # shared, so read-only
        rows = _EntryRows()
        sql, params = "app_id = ?" if app_id else _EntryRows.ALL, [app_id] if app_id else []
        if agent is not None:
            sql, params = sql + " AND agent_name = ?", [*params, agent]
        rows.add(self._conn, sql, params)
        return MappingProxyType(rows.out)

    def _add_word_scores(self, match: str, rows: list[dict]) -> None:
        """Set ``score`` on each row: the share of the terms in ``match`` it holds."""
        if not rows:
            return
        terms = match.split(" OR ")
        hits = dict.fromkeys((row["id"] for row in rows), 0)
        ids = list(hits)
        for start in range(0, len(ids), 200):
            part = ids[start : start + 200]
            marks = ",".join("?" for _ in part)
            for term in terms:
                for (row_id,) in self._conn.execute(
                    f"SELECT rowid FROM archive_fts WHERE archive_fts MATCH ? AND rowid IN ({marks})",
                    (term, *part),
                ):
                    hits[row_id] += 1
        for row in rows:
            row["score"] = hits[row["id"]] / len(terms)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    async def query(
        self,
        event_type: str | None = None,
        agent_name: str | None = None,
        app_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
        *,
        agents: list[str] | None = None,
        project: str | None = None,
        after_id: int | None = None,
        before_id: int | None = None,
        after_ts: float | None = None,
        before_ts: float | None = None,
        ascending: bool = False,
        order_by_id: bool = False,
    ) -> list[dict]:
        """Query the archive index with filters.

        ``after_id``/``before_id`` bound rows by id (strictly greater /
        less); ``after_ts``/``before_ts`` bound rows by timestamp (strictly
        greater / less). ``agents`` and ``project`` filter as in
        :meth:`search_fts`. ``ascending=True`` returns oldest first
        (default newest first). ``order_by_id=True`` orders by id alone (a
        strict total order); the default orders by timestamp then id.
        Bounds are combined with the other filters; they are the primitive
        cursor-paginated reads use so a single page asks SQLite only for the
        rows it needs.
        """
        conditions = []
        params: list = []

        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if agent_name:
            conditions.append("agent_name = ?")
            params.append(agent_name)
        if app_id:
            conditions.append("app_id = ?")
            params.append(app_id)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until:
            conditions.append("timestamp <= ?")
            params.append(until)
        if after_id is not None:
            conditions.append("id > ?")
            params.append(after_id)
        if before_id is not None:
            conditions.append("id < ?")
            params.append(before_id)
        if after_ts is not None:
            conditions.append("timestamp > ?")
            params.append(after_ts)
        if before_ts is not None:
            conditions.append("timestamp < ?")
            params.append(before_ts)
        if search:
            conditions.append("(summary LIKE ? OR data_json LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%"])
        scope, scope_params = _scope_clause(agents, project)
        if scope:
            conditions.append(scope.removeprefix(" AND "))
            params.extend(scope_params)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        direction = "ASC" if ascending else "DESC"
        order = f"id {direction}" if order_by_id else f"timestamp {direction}, id {direction}"
        params.extend([limit, offset])

        rows = self._conn.execute(
            f"SELECT * FROM archive_index {where} "
            f"ORDER BY {order} LIMIT ? OFFSET ?",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    async def query_by_ids(
        self, ids: list[int], event_type: str | None = None
    ) -> list[dict]:
        """Read exactly the rows with these ids (tsk-tsktju repair).

        ``id IN (...)`` in pieces of at most 200 ids (the SQLite parameter
        limit comfort zone), so a caller with two ids far apart reads two
        rows, not the whole span between them. Returns rows in id order.
        """
        rows: list[dict] = []
        ids = sorted(set(ids))
        for start in range(0, len(ids), 200):
            chunk = ids[start : start + 200]
            placeholders = ",".join("?" for _ in chunk)
            conditions = [f"id IN ({placeholders})"]
            params: list = list(chunk)
            if event_type:
                conditions.append("event_type = ?")
                params.append(event_type)
            where = " AND ".join(conditions)
            found = self._conn.execute(
                f"SELECT * FROM archive_index WHERE {where} ORDER BY id ASC",
                params,
            ).fetchall()
            rows.extend(dict(r) for r in found)
        return rows

    async def highest_id(self) -> int:
        """The highest archive id of any event type, 0 when the archive is empty."""
        row = self._conn.execute("SELECT MAX(id) FROM archive_index").fetchone()
        return row[0] or 0

    async def first_id_after(self, timestamp: float) -> int | None:
        """The lowest archive id with a later timestamp, None when there is none."""
        # "+id": with a plain MIN(id) SQLite walks the table from the first id,
        # with this it reads only the later rows from the timestamp index.
        row = self._conn.execute(
            "SELECT MIN(+id) FROM archive_index WHERE timestamp > ?", (timestamp,)
        ).fetchone()
        return row[0]

    async def get_event(self, event_id: int) -> dict | None:
        """Get a single event by index ID, including full data from JSONL."""
        row = self._conn.execute(
            "SELECT * FROM archive_index WHERE id = ?", (event_id,)
        ).fetchone()
        if not row:
            return None
        result = dict(row)
        # Parse stored data_json
        try:
            result["data"] = json.loads(result.get("data_json", "{}"))
        except (json.JSONDecodeError, TypeError):
            result["data"] = {}
        return result

    async def update_event_data_json(self, event_id: int, data: dict) -> None:
        """Update the data_json for an existing index row.

        Used by one-shot migrations that backfill fields (e.g. message kind)
        onto historical archive events. The JSONL source files are never
        modified; only the derived index is updated. ``rebuild()`` carries
        over ``acked_by`` and ``kind`` of agent messages, and no other field.
        """
        self._conn.execute(
            "UPDATE archive_index SET data_json = ? WHERE id = ?",
            (json.dumps(data, default=str), event_id),
        )
        self._conn.commit()

    async def count(
        self,
        event_type: str | None = None,
        since: float | None = None,
    ) -> int:
        """Count events with optional filters."""
        conditions = []
        params: list = []
        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        row = self._conn.execute(
            f"SELECT COUNT(*) as n FROM archive_index {where}", params
        ).fetchone()
        return row["n"]

    async def daily_summary(self, date: str | None = None) -> dict:
        """Get event counts by type for a given day (YYYY-MM-DD) or today."""
        if date:
            parts = date.split("-")
            dt = datetime(int(parts[0]), int(parts[1]), int(parts[2]), tzinfo=timezone.utc)
        else:
            dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        start = dt.timestamp()
        end = start + 86400

        rows = self._conn.execute(
            """SELECT event_type, COUNT(*) as n
               FROM archive_index
               WHERE timestamp >= ? AND timestamp < ?
               GROUP BY event_type""",
            (start, end),
        ).fetchall()
        return {
            "date": dt.strftime("%Y-%m-%d"),
            "events": {r["event_type"]: r["n"] for r in rows},
            "total": sum(r["n"] for r in rows),
        }

    async def daily_counts(self, days: int = 30, agent: str | None = None) -> list[dict]:
        """Per-day archived-event counts for the last ``days`` days, oldest first.

        One grouped query (used by the dashboard growth chart) rather than one
        ``daily_summary`` call per day. ``agent`` scopes the counts to one agent.
        """
        where = "timestamp >= ?"
        params: list = [time.time() - days * 86400]
        if agent is not None:
            where += " AND agent_name = ?"
            params.append(agent)
        rows = self._conn.execute(
            f"""SELECT date(timestamp, 'unixepoch') AS d, COUNT(*) AS n
               FROM archive_index WHERE {where}
               GROUP BY d ORDER BY d""",
            tuple(params),
        ).fetchall()
        return [{"date": r["d"], "count": r["n"]} for r in rows]

    async def recent(self, limit: int = 10, agent: str | None = None) -> list[dict]:
        """The most recent archived events as ``{kind, label, ts}``, newest first."""
        where = ""
        params: list = []
        if agent is not None:
            where = "WHERE agent_name = ?"
            params.append(agent)
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT event_type, timestamp, agent_name FROM archive_index "
            f"{where} ORDER BY timestamp DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [
            {
                "kind": r["event_type"],
                "label": f"{r['event_type']} by {r['agent_name'] or 'unknown'}",
                "ts": r["timestamp"],
            }
            for r in rows
        ]

    async def distinct_agents(self) -> int:
        """Number of distinct agents that have archived memories."""
        row = self._conn.execute(
            "SELECT COUNT(DISTINCT agent_name) AS n FROM archive_index "
            "WHERE agent_name IS NOT NULL"
        ).fetchone()
        return int(row["n"])

    async def scoped_total(self, agent: str | None = None) -> int:
        """Total archived events, optionally scoped to one ``agent``."""
        if agent is None:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM archive_index").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM archive_index WHERE agent_name = ?", (agent,)
            ).fetchone()
        return int(row["n"])

    async def top_by(self, column: str, limit: int = 5, agent: str | None = None) -> list[dict]:
        """Top ``{name, count}`` groups by ``column`` (agent_name or project)."""
        if column not in ("agent_name", "project"):
            raise ValueError(f"top_by column must be agent_name or project, got {column!r}")
        where = f"{column} IS NOT NULL"
        params: list = []
        if agent is not None:
            where += " AND agent_name = ?"
            params.append(agent)
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT {column} AS name, COUNT(*) AS n FROM archive_index "
            f"WHERE {where} GROUP BY {column} ORDER BY n DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [{"name": r["name"], "count": r["n"]} for r in rows]

    async def list_memories(self, agent: str | None = None, limit: int = 50) -> list[dict]:
        """Recent archived memories for browse: ``{text, agent, kind, ts}`` newest first.

        ``agent`` scopes to one agent (or the reserved ``user`` namespace); ``None``
        returns every namespace. The text comes from the event summary, falling
        back to the recorded payload's text/content/body field.
        """
        where = ""
        params: list = []
        if agent is not None:
            where = "WHERE agent_name = ?"
            params.append(agent)
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT event_type, timestamp, agent_name, summary, data_json "
            f"FROM archive_index {where} ORDER BY timestamp DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        out = []
        for r in rows:
            text = r["summary"] or ""
            if not text:
                try:
                    data = json.loads(r["data_json"] or "{}")
                    text = data.get("text") or data.get("content") or data.get("body") or ""
                except (ValueError, TypeError):
                    text = ""
            out.append({
                "text": text,
                "agent": r["agent_name"],
                "kind": r["event_type"],
                "ts": r["timestamp"],
            })
        return out

    # ------------------------------------------------------------------
    # Integrity verification
    # ------------------------------------------------------------------

    @staticmethod
    def verify_entry(line: str) -> bool:
        """Return True if the JSONL line passes its embedded SHA-256 check.

        Lines without a ``sha256`` key (written before checksums were added)
        are treated as valid; the check is additive and backwards-compatible.
        A missing or blank line is considered invalid.
        """
        line = line.strip()
        if not line:
            return False
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            return False
        stored = record.get("sha256")
        if stored is None:
            # Legacy entry, no checksum, pass through.
            return True
        # Recompute over the line as it was written, i.e. without the sha256
        # key.  Strip sha256 before reserialising to reconstruct the original
        # line that was hashed.
        original = dict(record)
        del original["sha256"]
        original_line = json.dumps(original, default=str)
        expected = hashlib.sha256(original_line.encode()).hexdigest()
        return stored == expected

    async def verify_day(self, date: str) -> dict:
        """Verify checksums for every entry in a day's JSONL file.

        Returns ``{"date": date, "total": N, "ok": M, "bad": K, "legacy": L}``
        where ``legacy`` counts entries without a checksum (pre-checksum rows).
        Does not raise on individual failures; the caller decides how to
        handle them.
        """
        parts = date.split("-")
        path = self._archive_dir / parts[0] / parts[1] / f"{parts[2]}.jsonl"
        gz_path = path.with_suffix(".jsonl.gz")

        lines: list[str] = []
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
        elif gz_path.exists():
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                lines = fh.readlines()

        total = ok = bad = legacy = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                bad += 1
                continue
            if record.get("sha256") is None:
                legacy += 1
                ok += 1
                continue
            if self.verify_entry(line):
                ok += 1
            else:
                bad += 1

        return {"date": date, "total": total, "ok": ok, "bad": bad, "legacy": legacy}

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    async def stats(self) -> dict:
        """Overall archive statistics."""
        total = self._conn.execute("SELECT COUNT(*) as n FROM archive_index").fetchone()["n"]
        oldest = self._conn.execute("SELECT MIN(timestamp) as ts FROM archive_index").fetchone()["ts"]
        newest = self._conn.execute("SELECT MAX(timestamp) as ts FROM archive_index").fetchone()["ts"]

        # Count JSONL files
        file_count = sum(1 for _ in self._rglob("*.jsonl"))
        gz_count = sum(1 for _ in self._rglob("*.jsonl.gz"))

        # Disk usage
        total_bytes = sum(f.stat().st_size for f in self._rglob("*") if f.is_file())

        return {
            "total_events": total,
            "oldest_event": oldest,
            "newest_event": newest,
            "active_files": file_count,
            "compressed_files": gz_count,
            "disk_usage_mb": round(total_bytes / (1024 * 1024), 2),
            "user_tracking_enabled": self._user_tracking_enabled,
        }

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def compress_old_files(self, days_old: int = 1) -> int:
        """Gzip JSONL files older than N days. Returns count compressed.

        The raw archive is eternal and lossless, so this is the only code path
        that deletes raw archive data. Every write is verified before the
        source is touched: the gz is written to a temp path, the gzip context
        closes (writing the trailer), then the finished file is fsynced,
        re-opened and decompressed for comparison, then os.replace'd onto the
        final path with a directory fsync (skipped silently where refused).
        A mismatch or any exception leaves the .jsonl in place and logs a
        warning.
        """
        cutoff = time.time() - (days_old * 86400)
        compressed = 0
        for jsonl in self._rglob("*.jsonl"):
            if jsonl.stat().st_mtime < cutoff:
                gz_path = jsonl.with_suffix(".jsonl.gz")
                if gz_path.exists():
                    continue
                tmp_path = jsonl.with_name(jsonl.name + ".gz.tmp")
                try:
                    with open(jsonl, "rb") as f_in:
                        source_bytes = f_in.read()
                    with gzip.open(tmp_path, "wb") as f_out:
                        f_out.write(source_bytes)
                    fd = os.open(tmp_path, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    with gzip.open(tmp_path, "rb") as f_verify:
                        if f_verify.read() != source_bytes:
                            raise ValueError(
                                f"gzip round-trip mismatch for {jsonl}: "
                                "decompressed bytes differ from source"
                            )
                    os.replace(tmp_path, gz_path)
                    dir_fd = None
                    try:
                        dir_fd = os.open(str(jsonl.parent), os.O_RDONLY)
                        os.fsync(dir_fd)
                    except OSError:
                        pass
                    finally:
                        if dir_fd is not None:
                            os.close(dir_fd)
                    jsonl.unlink()
                    compressed += 1
                except Exception:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                    logger.warning(
                        "compress_old_files: kept %s, .gz verification failed",
                        jsonl,
                    )
                    continue
        return compressed

    async def export_day(self, date: str) -> list[dict]:
        """Export all events for a specific day as a list of dicts."""
        parts = date.split("-")
        path = self._archive_dir / parts[0] / parts[1] / f"{parts[2]}.jsonl"
        gz_path = path.with_suffix(".jsonl.gz")

        events = []
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        events.append(json.loads(line))
        elif gz_path.exists():
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        events.append(json.loads(line))
        return events
