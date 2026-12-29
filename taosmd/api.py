"""High-level zero-config API for taOSmd agents.

The two entry points referenced by ``taosmd/docs/agent-rules.md`` (the
per-turn rules block agents copy into their instruction file):

    await taosmd.ingest(transcript, agent="my-agent")
    hits = await taosmd.search("what did we discuss about X?", agent="my-agent")

Stores are auto-discovered from ``~/.taosmd`` (override with ``data_dir=``
or the ``TAOSMD_DATA_DIR`` env var) and lazy-initialised on first call.
The ``config.json`` written by ``python -m taosmd.auto_setup`` is honoured
when present, so an agent that ran the install ritual gets sensible
embed-mode defaults without further wiring.

Ingest writes to the zero-loss archive (verbatim, append-only) and
embeds the same text into vector memory so a later ``search()`` can
reach it. Search returns hits in the agent-rules-contract shape:
``{text, source, timestamp, confidence, metadata}``.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from weakref import WeakValueDictionary

from .secret_filter import safe_summary

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = os.path.expanduser("~/.taosmd")
_stores_lock = asyncio.Lock()
_stores_cache: dict[str, dict] = {}
# (cache key, stores) out of the cache while close_stores waits and closes them.
_closing: list[tuple[str, dict]] = []
_CLOSE_POLL_S = 0.005
# The stores the running search / ingest holds; close_stores waits for them
# before closing anything.
_held_stores: contextvars.ContextVar[_HoldScope | None] = contextvars.ContextVar(
    "taosmd_held_stores", default=None
)
# One lock per (data_dir, agent) serialises the ingest check-then-write so two
# concurrent ingests of the same (agent, source_id) store exactly one row.
# The key is (data_dir, agent), which is coarser than the dedup key
# (agent, project, source_id): the same source_id on two projects of one agent
# is still two turns, but serialising per agent is enough to make concurrent
# retries of the same turn store exactly one row, and different agents on the
# same shelf never block each other. A WeakValueDictionary bounds the table: a
# lock is dropped as soon as no live caller holds it, so the map never grows
# without bound. Two live callers on one key always get the same lock object
# because both hold a strong reference while the guard serialises the lookup.
_ingest_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_ingest_locks_guard = asyncio.Lock()

#: A turn's source_id must be a non-empty string of at most this many chars.
_SOURCE_ID_MAX_LEN = 512


def _source_id_reject_message(sid) -> str:
    """Reject message for an invalid source_id.

    The id is capped (``repr(sid)[:80]``) so a huge source_id is never echoed
    in full in a 400 body. Shared by the service layer and the HTTP server.
    """
    return (
        "source_id must be a non-empty string of at most "
        f"{_SOURCE_ID_MAX_LEN} characters, got {repr(sid)[:80]}"
    )


def _resolve_data_dir(data_dir) -> str:
    if data_dir is not None:
        return os.fspath(data_dir)
    env = os.environ.get("TAOSMD_DATA_DIR")
    if env:
        return env
    return _DEFAULT_DATA_DIR


def _load_config(data_dir: str) -> dict:
    cfg_path = Path(data_dir) / "config.json"
    if not cfg_path.exists():
        return {}
    try:
        return json.loads(cfg_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("taosmd: failed to read %s: %s", cfg_path, exc)
        return {}


async def _ingest_lock_for(data_dir: str, agent: str) -> asyncio.Lock:
    """Per-(data_dir, agent) lock serialising ingest's check-then-write.

    Keyed on the resolved data dir and agent name: two agents on the same
    shelf never block each other, while concurrent ingests of the same
    (agent, source_id) serialize and store exactly one row. The lock key is
    coarser than the dedup key (agent, project, source_id) -- the same
    source_id on two projects of one agent is still two turns -- but
    serialising per agent is sufficient for the idempotency contract.
    """
    key = f"{data_dir}\x00{agent}"
    async with _ingest_locks_guard:
        lock = _ingest_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _ingest_locks[key] = lock
        return lock


def _is_lfs_pointer(p: Path) -> bool:
    """True if ``p`` is a Git LFS pointer file.

    LFS pointers are small (< 1024 bytes) text files starting with
    ``version https://git-lfs.github.com/spec/``. A 0-byte file is also
    treated as a pointer (no model present). A leading UTF-8 BOM is stripped
    before the prefix check.
    """
    try:
        if not p.exists():
            return False
        if p.stat().st_size == 0:
            return True
        if p.stat().st_size >= 1024:
            return False
        first_bytes = p.read_bytes()[:64]
        if first_bytes.startswith(b"\xef\xbb\xbf"):
            first_bytes = first_bytes[3:]
        return first_bytes.startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def _has_onnx_model(d: Path) -> bool:
    """True if ``d`` holds an ONNX model at the root or under ``onnx/``.

    Git LFS pointer files (which are small text files, not real models)
    are explicitly rejected.
    """
    root_model = d / "model.onnx"
    onnx_model = d / "onnx" / "model.onnx"
    return (root_model.exists() and not _is_lfs_pointer(root_model)) or (
        onnx_model.exists() and not _is_lfs_pointer(onnx_model)
    )


def _resolve_onnx_path(data_dir: str, model_name: str = "minilm-onnx") -> str | None:
    """Find the ONNX embedding model directory for ``model_name``.

    Search order: ``$TAOSMD_ONNX_PATH`` (honoured only for the MiniLM default,
    to preserve existing installs), ``<data_dir>/models/<model_name>``,
    ``$TAOSMD_DIR/models/<model_name>`` (set by ``scripts/setup.sh``). Returns
    None when no candidate holds a ``model.onnx`` (root or ``onnx/`` subdir).
    The directory name is the embedder identity, so the dense default can move
    (e.g. MiniLM to arctic-embed-s) by changing one config value.
    """
    env = os.environ.get("TAOSMD_ONNX_PATH")
    if model_name == "minilm-onnx" and env and _has_onnx_model(Path(env)):
        return env
    candidates = [
        Path(data_dir) / "models" / model_name,
        Path(os.environ.get("TAOSMD_DIR", os.path.expanduser("~/taosmd")))
        / "models"
        / model_name,
    ]
    for candidate in candidates:
        if _has_onnx_model(candidate):
            return str(candidate)
    return None


class _HoldScope:
    """The stores one running operation holds, and the task that runs it."""

    def __init__(self, inherited=()):
        self.task = asyncio.current_task()
        self.open = True
        self.held: list = []
        for resolved, stores in inherited:
            self.hold(resolved, stores)

    def hold(self, resolved: str, stores: dict) -> None:
        stores["in_flight"] = stores.get("in_flight", 0) + 1
        self.held.append((resolved, stores))

    def release(self) -> None:
        self.open = False
        for _, stores in self.held:
            stores["in_flight"] -= 1


def _open_scope() -> _HoldScope | None:
    """The current scope, unless the operation that owned it has ended.

    A task started inside an operation inherits its context and can outlive it.
    """
    scope = _held_stores.get()
    return scope if scope is not None and scope.open else None


def _holds_stores(fn):
    """Make :func:`close_stores` wait until ``fn`` is done with its stores."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        outer = _open_scope()
        if outer is not None and outer.task is asyncio.current_task():
            return await fn(*args, **kwargs)
        # A child task counts for itself, since it may outlive its parent. It
        # starts with the parent's stores, which may be out of the cache by now.
        scope = _HoldScope(outer.held if outer is not None else ())
        token = _held_stores.set(scope)
        try:
            return await fn(*args, **kwargs)
        finally:
            # Count down first: reset() raises if an abandoned coroutine is
            # finalised from another context, and the count must still drop.
            scope.release()
            _held_stores.reset(token)

    return wrapper


def _hold(resolved: str, stores: dict) -> dict:
    scope = _open_scope()
    if scope is not None:
        scope.hold(resolved, stores)
    return stores


def _closing_for(resolved: str) -> dict | None:
    """The stores of this data dir that :func:`close_stores` is closing."""
    if not _closing:
        return None
    real = os.path.realpath(resolved)
    for key, stores in _closing:
        if key == resolved or stores["real_dir"] == real:
            return stores
    return None


async def _open_stores(resolved: str) -> dict:
    """Open and cache the stores of a data dir. Call with ``_stores_lock`` held."""
    from taosmd.archive import ArchiveStore
    from taosmd.knowledge_graph import TemporalKnowledgeGraph
    from taosmd.vector_memory import VectorMemory

    path = Path(resolved)
    path.mkdir(parents=True, exist_ok=True)
    config = _load_config(resolved)
    embed_mode = config.get("vector_memory", {}).get("embed_mode", "onnx")
    # The dense embedder is configurable (seeded from the recommended recipe
    # at setup): the low tiers default to arctic-embed-s, others to MiniLM.
    embed_model = config.get("vector_memory", {}).get("embed_model", "minilm-onnx")
    onnx_path = (
        _resolve_onnx_path(resolved, embed_model) if embed_mode == "onnx" else ""
    )
    configured_mode = embed_mode
    if embed_mode == "onnx" and onnx_path is None:
        logger.warning(
            "taosmd: ONNX model not found under %s/models or $TAOSMD_DIR; "
            "falling back to qmd embed mode (set TAOSMD_ONNX_PATH or run setup.sh).",
            resolved,
        )
        embed_mode = "qmd"

    archive = ArchiveStore(
        archive_dir=str(path / "archive"),
        index_path=str(path / "archive-index.db"),
    )
    await archive.init()
    # Storage-format mode is a per-store (per-data-dir) property, not a
    # per-agent query knob: late-interaction stores per-token matrices and
    # cannot coexist with pooled vectors in one store. It is read from
    # config (seeded from the recommended recipe at setup) so the live
    # store is actually built in the mode the recipe asks for, closing the
    # gap where the lateint recipe was recommended but silently ignored.
    vm_cfg = config.get("vector_memory", {})
    vmem = VectorMemory(
        db_path=str(path / "vector-memory.db"),
        embed_mode=embed_mode,
        onnx_path=onnx_path or "",
        late_interaction=bool(vm_cfg.get("late_interaction", False)),
        colbert_model=vm_cfg.get("colbert_model", "") or "",
        long_text_pieces=bool(vm_cfg.get("long_text_pieces", False)),
        data_dir=str(path),
        # Nothing about the vectors may stop archiving: the store then
        # opens with vectors off rather than raising.
        requested_embed_mode=configured_mode,
        degrade_on_mismatch=True,
    )
    await vmem.init()
    kg = TemporalKnowledgeGraph(db_path=str(path / "knowledge-graph.db"))
    await kg.init()
    from taosmd.claims.store import ClaimStore  # noqa: PLC0415

    claims = ClaimStore(db_path=str(path / "claims.db"))
    await claims.init()
    from taosmd.mentions import MentionStore  # noqa: PLC0415

    mentions = MentionStore(db_path=str(path / "a2a-mentions.db"))
    await mentions.init()
    from taosmd.receipts import ReceiptStore  # noqa: PLC0415

    receipts = ReceiptStore(db_path=str(path / "a2a-receipts.db"))
    await receipts.init()

    stores = {
        "archive": archive,
        "vector": vmem,
        "kg": kg,
        "claims": claims,
        "mentions": mentions,
        "receipts": receipts,
        "data_dir": str(path),
        "real_dir": os.path.realpath(path),
        "thread": threading.get_ident(),
        "close_begun": False,
    }
    _stores_cache[resolved] = stores
    from taosmd.a2a_delivery import Threads  # noqa: PLC0415

    try:
        await archive.a2a_fill_gap(Threads(str(path)))
    except Exception as exc:  # noqa: BLE001 - the next message sent does it again
        logger.warning("taosmd: could not make missing delivery rows on open (%s): %s", type(exc).__name__, str(path))
    # Uses these stores: _ensure_stores would wait for the lock held here.
    await _restore_pending(stores, _RESTORE_AT_OPEN, "open")
    return stores


async def _ensure_stores(data_dir=None) -> dict:
    """Lazy-init and cache the {archive, vector, kg} stores for a data dir.

    A separate cache entry per resolved data_dir means tests can pass an
    isolated tmpdir without polluting the production cache.
    """
    resolved = _resolve_data_dir(data_dir)
    # An operation that already holds these stores keeps using them, also while
    # a close is waiting for it.
    scope = _open_scope()
    for key, stores in scope.held if scope is not None else ():
        if key == resolved:
            return stores
    while True:
        cached = _stores_cache.get(resolved)
        if cached is not None:
            return _hold(resolved, cached)
        closing = _closing_for(resolved)
        if closing is None:
            async with _stores_lock:
                # Both may have changed while waiting for the lock.
                cached = _stores_cache.get(resolved)
                if cached is None and _closing_for(resolved) is None:
                    cached = await _open_stores(resolved)
                if cached is not None:
                    return _hold(resolved, cached)
        # The files are being closed: a second set must not open beside the
        # first. An operation that holds other stores may be what that close
        # waits for, so it must not wait for the close: it joins the operations
        # the close waits for. That is safe until the closing has begun.
        elif scope is not None and scope.held and not closing["close_begun"]:
            return _hold(resolved, closing)
        else:
            await asyncio.sleep(_CLOSE_POLL_S)


async def close_stores(data_dir=None) -> int:
    """Close the cached stores, releasing their SQLite handles.

    Args:
        data_dir: The data dir to close, resolved as for :func:`ingest`.
            ``None`` closes every data dir open in this process.

    Returns:
        How many data dirs were closed. Closing again, or closing a data dir
        that was never opened, returns 0. A later call reopens the stores.

    Concurrency:
        ``search``, ``answer_context``, ``ingest`` and ``ingest_batch``
        calls already running are waited for, and calls that start meanwhile
        reopen the stores after the close. The caller must make sure nothing
        else is using the stores: other ``taosmd`` calls, service calls,
        background collection indexing, or a store object taken from them.
        There is no timeout: bound it with ``asyncio.wait_for`` if that
        matters; cancelling while it waits closes nothing.

        Call it on the thread and event loop that use the stores (SQLite
        connections are thread-bound). Under :func:`taosmd.serve` that is the
        server's service loop.

    Raises:
        RuntimeError: Called from a thread other than the one that opened the
            stores, whether or not a close is already running; nothing is
            closed and the call does not wait.
        Exception: The first error from a store's ``close``, raised after the
            other stores were closed and the entry dropped from the cache.
    """
    resolved = None if data_dir is None else _resolve_data_dir(data_dir)
    real = None if resolved is None else os.path.realpath(resolved)

    def _wanted(key: str, stores: dict) -> bool:
        return resolved is None or key == resolved or stores["real_dir"] == real

    me = threading.get_ident()

    def _refuse_other_thread(entries: list[tuple[str, dict]]) -> None:
        if any(stores["thread"] != me for _, stores in entries):
            raise RuntimeError(
                "close_stores() must run on the thread that opened the stores"
            )

    def _close_running() -> bool:
        """Whether these stores are being closed. One that runs on another
        thread is refused, not waited for: the wait would end in a 0."""
        running = [(k, v) for k, v in _closing if _wanted(k, v)]
        _refuse_other_thread(running)
        return bool(running)

    while True:
        # The files are free only when a close that is already running is done.
        while _close_running():
            await asyncio.sleep(_CLOSE_POLL_S)
        # The lock waits for a first open that is under way.
        async with _stores_lock:
            # Another close can have started while this call waited for the lock.
            if _close_running():
                continue
            entries = [(k, v) for k, v in _stores_cache.items() if _wanted(k, v)]
            _refuse_other_thread(entries)
            # Out of the cache in the same step: _ensure_stores must never see
            # a half-closed entry there.
            for entry in entries:
                del _stores_cache[entry[0]]
                _closing.append(entry)
            break
    # Wait without the lock: a call that is waited for may need it to open
    # another data dir.
    try:
        try:
            while any(stores.get("in_flight") for _, stores in entries):
                await asyncio.sleep(_CLOSE_POLL_S)
        except BaseException:
            _stores_cache.update(entries)
            raise
        for _, stores in entries:
            stores["close_begun"] = True
        error: BaseException | None = None
        for _, stores in entries:
            # The archive goes last: its close is the only one that can wait.
            for name in sorted(stores, key=lambda n: n == "archive"):
                close = getattr(stores[name], "close", None)
                if close is None:
                    continue
                try:
                    await close()
                except BaseException as exc:  # close the rest, then re-raise
                    logger.warning("taosmd: closing the %s store failed: %r", name, exc)
                    error = error or exc
        if error is not None:
            raise error
    finally:
        for entry in entries:
            _closing.remove(entry)
    return len({stores["real_dir"] for _, stores in entries})


def _rows_from_now(vmem, agent: str):
    """``vmem.rows_from_now``, or None: a turn is archived whatever the state of
    the vector file."""
    try:
        return vmem.rows_from_now(agent)
    except sqlite3.Error as exc:
        logger.warning("taosmd: the vector rows cannot be read (%s)", exc)
        return None


async def _add_vector(
    vmem, text: str, meta: dict, since=None, hides=None, archived_at=None
) -> int:
    """``vmem.add``, with a refused vector reported as -1.

    The archive row is already written by now, so the caller carries on.
    """
    from taosmd.vector_memory import StoreModeMismatch  # noqa: PLC0415

    try:
        return await vmem.add(
            text, metadata=meta, since=since, hides=hides, archived_at=archived_at
        )
    except StoreModeMismatch as exc:
        logger.warning("taosmd: vector not written: %s", exc)
        return -1


def _session_meta(item: dict) -> dict:
    """The session fields of a turn (``session_id``, ``turn_index``,
    ``session_date``) as vector metadata; malformed values are left out.

    One builder for ingest, reindex and reconcile, so a rebuilt row keeps the
    session structure the hot path wrote. Control characters in session_date
    are replaced with spaces and values are capped at 200 chars. A session_id
    carrying control characters or over 200 characters is left out entirely
    and never rewritten (display may shorten it); in either case the field
    name is added to ``_sanitised_fields`` when anything changed.
    """
    from .answer_context import _sanitise_field, _identifier_malformed  # noqa: PLC0415

    out: dict = {}
    sanitised: list[str] = []
    sid = item.get("session_id")
    if isinstance(sid, (str, int)) and not isinstance(sid, bool):
        sid_str = str(sid)
        if _identifier_malformed(sid_str):
            # Left out and never rewritten: control characters or over-long ids
            # must not merge distinct sessions by sharing a prefix.
            sanitised.append("session_id")
        else:
            out["session_id"] = sid_str
    tix = item.get("turn_index")
    if isinstance(tix, int) and not isinstance(tix, bool):
        out["turn_index"] = tix
    sdate = item.get("session_date")
    if isinstance(sdate, str) and sdate:
        val, changed = _sanitise_field(sdate)
        out["session_date"] = val
        if changed:
            sanitised.append("session_date")
    if sanitised:
        out["_sanitised_fields"] = sanitised
    return out


def _normalize_transcript(transcript) -> list[dict]:
    """Coerce common shapes into a list of structured turn dicts.

    Accepts a string (one turn, role unknown), a single dict (treated as
    one turn), or any iterable of strings/dicts. Strings inside an
    iterable each become a one-turn dict with role ``"unknown"``.
    """
    if isinstance(transcript, str):
        return [{"role": "unknown", "content": transcript}]
    if isinstance(transcript, dict):
        return [dict(transcript)]
    if isinstance(transcript, Iterable):
        out: list[dict] = []
        for item in transcript:
            if isinstance(item, str):
                out.append({"role": "unknown", "content": item})
            elif isinstance(item, dict):
                out.append(dict(item))
            else:
                out.append({"role": "unknown", "content": str(item)})
        return out
    raise TypeError(
        f"transcript must be str, dict, or iterable, got {type(transcript).__name__}"
    )


def _find_archive_row_by_source_id(
    archive, agent: str, project: str | None, source_id: str
) -> dict | None:
    """Find an archive row carrying ``source_id`` in its stored turn data.

    Dedup fallback for when no vector row exists: an empty turn, or a degraded
    vector store where ``add()`` returned -1, both write the archive row
    (stamped with ``source_id`` in the turn data) but no vector row. Without
    this fallback a retry of that turn would archive it twice. Matches
    (agent, project, source_id) exactly and returns the existing archive row's
    id, or None when nothing is archived under that key.
    """
    conditions = ["event_type = 'conversation'"]
    params: list = []
    if agent:
        conditions.append("agent_name = ?")
        params.append(agent)
    if project is None:
        conditions.append("project IS NULL")
    else:
        conditions.append("project = ?")
        params.append(project)
    where = " AND ".join(conditions)
    rows = archive._conn.execute(
        f"SELECT id, data_json FROM archive_index WHERE {where}", params
    ).fetchall()
    for row in rows:
        try:
            data = json.loads(row["data_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and data.get("source_id") == source_id:
            return {"archive_span_id": row["id"], "vector_id": None}
    return None


def _archived_without_vector(archive, vmem, agent: str) -> dict[tuple, dict]:
    """``{(source_id, text, project): archive row}`` of ``agent``'s batch items
    that never got a vector, so a batch sent again does not archive them a second
    time. The text is as archived, so an item with a secret in it never matches.

    An item whose vector row is hidden is left out: sending it again is how
    retired content comes back.
    """
    have = vmem.archived_rows(agent, fresh=True)
    out: dict[tuple, dict] = {}
    for row in archive._conn.execute(
        "SELECT id, project, data_json FROM archive_index "
        "WHERE event_type = 'conversation' AND agent_name = ? ORDER BY id",
        (agent,),
    ):
        if row["id"] in have:
            continue
        try:
            data = json.loads(row["data_json"] or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        user_md = data.get("metadata") if isinstance(data, dict) else None
        if isinstance(user_md, dict) and isinstance(user_md.get("source_id"), str):
            out.setdefault(
                (user_md["source_id"], str(data.get("content", "")), row["project"] or None),
                {"id": row["id"], "project": row["project"], "data": data},
            )
    return out


def _coerce_event_ts(value) -> float:
    """Coerce an event timestamp to a float epoch-seconds UTC value.

    int or float (never bool): epoch seconds. str: parsed with
    datetime.fromisoformat (a trailing "Z" is accepted); a naive string
    with no UTC offset is rejected. bool, NaN, negative or any other type
    raises ValueError.
    """
    if isinstance(value, bool):
        raise ValueError(f"invalid event timestamp: {value!r}")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"invalid event timestamp: {value!r}")
        if value < 0:
            raise ValueError(f"invalid event timestamp: {value!r}")
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid event timestamp: {value!r}") from exc
        if dt.tzinfo is None:
            raise ValueError(f"naive event timestamp: {value!r}")
        return float(dt.astimezone(timezone.utc).timestamp())
    raise ValueError(f"invalid event timestamp: {value!r}")


# Turns without claims that one ingest call, and one opening of the stores,
# try to restore.
_RESTORE_PER_CALL = 20
_RESTORE_AT_OPEN = 200
_RESTORE_SECONDS = 5  # a pass ends after the turn that takes it past this


async def _write_turn_claims(claims, span_id: int, text: str, call: str) -> int:
    """Extract and store the claims of one archived turn, all or none.

    Returns the number of new claim rows. The text is redacted here also when it
    comes from the archive: rows of older versions can hold a secret.
    """
    from taosmd.claims.extract import claims_from_text, regex_extractor_id  # noqa: PLC0415
    from taosmd.secret_filter import redact_secrets  # noqa: PLC0415

    found = claims_from_text(redact_secrets(text)[0], span_id)
    return await claims.add_turn(
        span_id, found, extractor_id=regex_extractor_id(), run_id=call
    )


async def _unchecked_spans(claims, span_ids: list[int], call: str) -> set[int] | None:
    """The span ids in no claim and not in the coverage log.

    None when the claims store cannot be read.
    """
    if claims is None or not span_ids:
        return set()
    from taosmd.claims.extract import regex_extractor_id  # noqa: PLC0415

    try:
        left = set(span_ids) - await claims.claimed_span_ids(list(span_ids))
        return left - await claims.covered_span_ids(
            regex_extractor_id(), "claims", sorted(left)
        )
    except sqlite3.Error as exc:
        logger.warning("taosmd %s: the claims store cannot be read (%s)", call, exc)
        return None


async def _restore_pending(stores: dict, limit: int, call: str) -> None:
    """Make the missing claims of at most ``limit`` pending turns, oldest first.

    Claims only, never a vector. A turn that fails again stays pending and ends
    the pass. Never raises: the caller's own work is done already.
    """
    end = time.monotonic() + _RESTORE_SECONDS
    try:
        vmem, claims = stores["vector"], stores.get("claims")
        ids = [span for span, _ in vmem.claims_pending()[:limit]]
        if not ids or claims is None:
            return
        marks = ",".join("?" * len(ids))
        rows = {
            row["id"]: row["data_json"]
            for row in stores["archive"]._conn.execute(
                "SELECT id, data_json FROM archive_index "
                f"WHERE event_type = 'conversation' AND id IN ({marks})",
                ids,
            )
        }
        unchecked = await _unchecked_spans(claims, list(rows), call)
        if unchecked is None:
            return
        # Done already: a turn that has its claims, or has no archive row.
        done = [span for span in ids if span not in unchecked]
        try:
            for span in ids:
                if span in unchecked:
                    try:
                        data = json.loads(rows[span])
                        text = str(data.get("content", "")).strip()
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        text = ""
                    await _write_turn_claims(claims, span, text, call)
                    done.append(span)
                    if time.monotonic() >= end:
                        break  # the rest stays pending
                    await asyncio.sleep(0)
        finally:
            vmem.clear_claims_pending(done)
    except Exception as exc:
        logger.warning(
            "taosmd %s: missing claims could not be restored (%s); they stay pending",
            call, exc,
        )


def _clear_pending(vmem, agent: str, done: set[int], call: str) -> None:
    """Forget the pending turns of ``agent`` that are in ``done``."""
    try:
        vmem.clear_claims_pending(
            [span for span, _ in vmem.claims_pending(agent) if span in done]
        )
    except sqlite3.Error as exc:
        logger.warning("taosmd %s: pending turns could not be cleared (%s)", call, exc)


class _ClaimsStep:
    """The claims step of one call. A claims failure stops nothing.

    After the first failure the claims store is not tried again in the call,
    because every try can wait for the busy timeout. Each turn left without
    claims is counted in ``failures`` and remembered in the vector store, until
    that write fails once too: ``reconcile`` finds the turns not remembered.
    """

    def __init__(self, stores: dict, agent: str, call: str):
        self.stores = stores
        self.agent = agent
        self.call = call
        self.failures = 0
        self.restored = 0  # new claim rows
        self.done: set[int] = set()  # span ids whose claims are in
        self._unremembered = False  # a key could not be written: try no more

    async def add(self, span_id, text: str) -> bool:
        """Store the claims of archive turn ``span_id``. False if that failed."""
        claims = self.stores.get("claims")
        if claims is None or not isinstance(span_id, int) or span_id < 0:
            return True
        if span_id in self.done:  # a retry of a turn from this same call
            return True
        if not self.failures:
            try:
                self.restored += await _write_turn_claims(claims, span_id, text, self.call)
                self.done.add(span_id)
                return True
            except sqlite3.Error as exc:
                logger.warning(
                    "taosmd %s: the claims of a turn could not be written (%s); "
                    "it is archived, and claim_failures counts such turns",
                    self.call, exc,
                )
        self.failures += 1
        if not self._unremembered:
            try:
                self.stores["vector"].set_claims_pending(span_id, self.agent)
            except sqlite3.Error as exc:
                self._unremembered = True
                logger.warning(
                    "taosmd %s: a turn without claims could not be remembered (%s); "
                    "`taosmd reconcile` finds such turns",
                    self.call, exc,
                )
        return False

    async def restore_pending(self) -> None:
        """After a claims write that worked, restore some turns left earlier."""
        if self.done and not self.failures:
            await _restore_pending(self.stores, _RESTORE_PER_CALL, self.call)


def _turn_meta(
    turn: dict, agent: str, project: str | None, source_id: str | None, span_id
) -> dict:
    """The vector metadata of one turn as :func:`ingest` stores it.

    One builder for a new turn and for the retry that adds its vector later
    from the archived turn.
    """
    meta: dict = {"agent": agent}
    if project:
        meta["project"] = project
    role = turn.get("role")
    if role is not None:
        from .answer_context import _sanitise_field  # noqa: PLC0415

        if isinstance(role, str):
            role_s, role_changed = _sanitise_field(role)
            meta["role"] = role_s
            if role_changed:
                meta.setdefault("_sanitised_fields", [])
                if "role" not in meta["_sanitised_fields"]:
                    meta["_sanitised_fields"].append("role")
        else:
            meta["role"] = role
    if "timestamp" in turn:
        meta["timestamp"] = turn["timestamp"]
    # Session structure, so answer_context() can rebuild a turn's
    # neighbours in order and head each session with its own date. All
    # three are optional and only ever added to NEW rows.
    session_meta = _session_meta(turn)
    sanitised = session_meta.pop("_sanitised_fields", [])
    meta.update(session_meta)
    if sanitised:
        meta.setdefault("_sanitised_fields", [])
        for f in sanitised:
            if f not in meta["_sanitised_fields"]:
                meta["_sanitised_fields"].append(f)
    # Idempotency key, same name and storage as ingest_batch:
    # source_id in the stored user metadata of the vector row.
    if source_id is not None:
        meta["source_id"] = source_id
    # Provenance: tag the vector row with its archive span so the recall
    # gate can look up the verification status of the claims it backs.
    if isinstance(span_id, int) and span_id >= 0:
        meta["archive_span_id"] = span_id
    return meta


def _entry_app_id(item: dict, project: str | None, where: str) -> str | None:
    """The archive ``app_id`` of an item that is one version of an entry, else None.

    An item is one when its metadata has an ``entry_key``. Raises ValueError when
    another field it then needs is missing or wrong; nothing is guessed.
    """
    meta = item.get("metadata") or {}
    if "entry_key" not in meta:
        return None
    from .archive import entry_app_id  # noqa: PLC0415

    for field in ("entry_key", "source_path"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f"{where}.metadata.{field} (non-empty string) is required for an entry")
    version = meta.get("version")
    if type(version) is not int or not 0 <= version < 2**53:
        raise ValueError(f"{where}.metadata.version (whole number, 0 to 2**53 - 1) is required for an entry")
    if not isinstance(meta.get("removed", False), bool):
        raise ValueError(f"{where}.metadata.removed must be true or false")
    if item.get("id") != f"{meta['source_path']}#{meta['entry_key']}@{version}":
        raise ValueError(f"{where}.id must be '<source_path>#<entry_key>@<version>' for an entry")
    return entry_app_id(project, meta["source_path"], meta["entry_key"])


async def _settle_entries(stores: dict, agent: str, app_ids=(None,)) -> None:
    """Hide the vector rows of older versions and of removed entries.

    Worked out from the archive, so the order in which versions arrive does not
    matter and a run that was cut short is made good by the next one.
    """
    from .vector_memory import NEWER_VERSION  # noqa: PLC0415

    vmem = stores["vector"]
    outdated: dict[int, int] = {}
    for app_id in app_ids:
        outdated.update(stores["archive"].outdated_entries(agent, app_id))
    if not outdated:
        return
    for row_id, span in vmem.visible_rows_from(outdated):
        await vmem.supersede(
            row_id, agent=agent, reason=NEWER_VERSION,
            ref=f"archive:{outdated[span]}", caller="entries",
        )


def _may_add_vector(vmem, agent: str, data: dict) -> bool:
    """Whether a retry may add the vector of an archived turn that has none.

    Not when an old row without an archive id, visible or hidden, has its words:
    it may be the row of this very turn.
    """
    for text in {str(data.get("content", "")).strip(), _stored_text(data)}:
        if any(r["span"] is None for r in vmem.rows_of(agent, "text = ?", text)):
            return False
    return True


async def _retry_turn(
    stores: dict, claims_step: _ClaimsStep, agent: str, source_id: str, span_id: int, hides
) -> int | None:
    """Make what an archived turn sent again still lacks: claims, then vector.

    Returns the new row id, -1 if the vector write failed, and None if no vector
    was due or the row was written hidden, as the turn's words are. ``hides`` is
    ``vmem.hidden_words`` for the whole call. Nothing is done while vectors are
    off, or if the turn has a row.
    """
    vmem = stores["vector"]
    if vmem.vectors_disabled or vmem._write_refused:
        return None
    since = _rows_from_now(vmem, agent)
    if span_id in vmem.archived_rows(agent, fresh=True):
        return None
    row = stores["archive"]._conn.execute(
        "SELECT project, data_json, timestamp FROM archive_index WHERE id = ?", (span_id,)
    ).fetchone()
    data = json.loads(row["data_json"])
    text = str(data.get("content", "")).strip()
    if not text:
        return None
    await claims_step.add(span_id, text)
    if not _may_add_vector(vmem, agent, data):
        return None
    # If the words were hidden since, a retry must not show them again; sending
    # them again in a batch still does, on purpose.
    meta = _turn_meta(data, agent, row["project"], source_id, span_id)
    left = hides.left
    new_id = await _add_vector(vmem, text, meta, since, hides, row["timestamp"])
    if hides.left > left or new_id in hides.added:
        return None
    if new_id == -1:
        return -1
    # Another process may have added this turn hidden meanwhile: add() gives its id.
    stored = vmem._conn.execute(
        "SELECT valid_to FROM vector_memory WHERE id = ?", (new_id,)
    ).fetchone()
    return None if stored is None or stored[0] is not None else new_id


@_holds_stores
async def ingest(
    transcript,
    *,
    agent: str,
    project: str | None = None,
    data_dir=None,
    timestamp=None,
    role=None,
) -> dict:
    """Shelve a transcript into the zero-loss archive and embed it for search.

    Per the agent-rules contract: call after every meaningful exchange.
    Verbatim text is preserved in the append-only archive; a copy is
    embedded into vector memory so a later ``search()`` can find it.

    A turn whose text can never be embedded (for example half a surrogate
    pair) answers ``degraded`` on every retry. A client should repeat a
    degraded turn a fixed number of times and then stop; the turn is safe in
    the archive.

    Args:
        transcript: A single message (str), a structured turn dict
            (``{"role", "content", optional "timestamp"}``), or an iterable
            of either. A turn dict may also carry ``session_id``,
            ``turn_index`` (its position in the session) and
            ``session_date``; these let :func:`taosmd.answer_context` rebuild
            the turn's neighbours in order and date the session.
        agent: Registered agent name. Auto-registered if absent.
        project: Optional project fingerprint for cross-agent memory sharing.
            When set, memories are tagged with this project ID so that
            different agents working on the same project can find each
            other's memories via ``search(..., also_include=[...])``.
            Use ``taosmd.project.get_project_id()`` for automatic detection.
            The dedup key for ``source_id`` is (agent, project, source_id):
            the same source_id on two different shelves or projects is two
            different turns and both are stored.
        data_dir: Optional taosmd data dir. Defaults to ``$TAOSMD_DATA_DIR``
            or ``~/.taosmd``.
        timestamp: Optional event time applied to every turn that does not
            already carry its own ``timestamp``. Accepts epoch seconds (int or
            float) or an ISO-8601 string with a UTC offset (a trailing "Z"
            is accepted); naive strings are rejected with ValueError. The
            coerced value is stored on each turn as ``timestamp`` and
            ``event_timestamp`` next to the archive's own ingestion time.
        role: Optional role applied to every turn that does not already
            carry one (a bare string turn normalises to role "unknown", so
            this defaults its role).

    Returns:
        ``{"archived": int, "agent": str, "project": str|None, "data_dir": str}`` where ``archived``
        is the count of turns that were archived (including empty/whitespace
        turns). When a turn is a duplicate of an already-stored source_id, no
        new archive row is written and the result additionally carries
        ``"duplicate": True`` and ``"archive_id"`` of the existing row. When
        several duplicates exist, only the first one found -- first in the
        items' order -- is reported.
        ``"vector_id"`` is always present when ``duplicate`` is reported: it
        holds the existing vector row's real id when that row is still
        visible (a TTL-expired row is still on disk, so its real id is
        reported). A turn that was archived but has no vector row, visible or
        hidden, is finished by the retry: its claims and its vector are made
        from the archived turn, and ``"vector_id"`` is the new row. It is
        ``None`` when the vector row is hidden by supersede, when the words of
        the turn were hidden after it was archived (its new row is then hidden
        too, see :func:`reconcile`), when the turn is empty, while vectors are
        off (the retry then changes nothing), when the vector write fails again
        (counted in ``vector_failures``), and
        when an old row without an archive id has the same words (the retry
        then makes the claims only). Supersede hides a turn but never deletes
        it (zero-loss), so retrying a superseded turn does not resurrect it.
        An archive row that originated from ``/ingest/batch`` and has a vector
        row is found the same way and reports the identical keys; one without a
        vector row is not found by its id. ``source_id`` is validated
        before the agent registry or any store is touched, so an invalid
        ``source_id`` raises before anything is written: no registry entry for
        a new agent and no store files. When one or more vector writes fail
        (embedder down), ``"vector_failures": int`` and ``"degraded": True``
        are added: the turns are safe in the archive but not searchable until
        :func:`reconcile` repairs the gap. When the claims of one or more turns
        could not be written, ``"claim_failures": int`` (the number of turns)
        is added. Those turns are archived and searchable as usual.
    """
    if not agent:
        raise ValueError("agent name is required")
    default_role = role
    items = _normalize_transcript(transcript)

    # Validate every source_id before the agent registry or any store is
    # touched, so an invalid source_id raises before anything is written:
    # no registry entry for a new agent, no store files, not even a lock.
    for item in items:
        sid = item.get("source_id")
        if sid is not None and (
            not isinstance(sid, str) or not sid or len(sid) > _SOURCE_ID_MAX_LEN
        ):
            raise ValueError(_source_id_reject_message(sid))

    stores = await _ensure_stores(data_dir)

    from taosmd.agents import ensure_agent, update_stats

    ensure_agent(agent, data_dir=data_dir)

    lock = await _ingest_lock_for(stores["data_dir"], agent)
    async with lock:
        archived = 0
        vector_failures = 0
        claims_step = _ClaimsStep(stores, agent, "ingest")
        hides = stores["vector"].hidden_words(agent, caller="ingest")  # for retries
        duplicate = False
        duplicate_archive_id: int | None = None
        duplicate_vector_id: int | None = None
        for item in items:
            if "timestamp" in item:
                item["timestamp"] = _coerce_event_ts(item["timestamp"])
            elif timestamp is not None:
                item["timestamp"] = _coerce_event_ts(timestamp)
            if "timestamp" in item:
                item["event_timestamp"] = item["timestamp"]
            if default_role is not None and item.get("role") in (None, "unknown"):
                item["role"] = default_role

            raw_text = str(item.get("content", ""))
            source_id = item.get("source_id")

            # Idempotent retry: dedup check before the archive write so the
            # append-only archive never gains a duplicate row.
            existing = None
            if source_id is not None:
                existing = stores["vector"].find_row_by_source_id(
                    source_id, agent=agent, project=project
                )
                if existing is None:
                    # No vector row: an empty turn, or a degraded vector store
                    # where add() returned -1, writes the archive row (stamped
                    # with source_id) but no vector row. Fall back to the
                    # archive so a retry is still reported as a duplicate
                    # instead of archiving the turn twice.
                    existing = _find_archive_row_by_source_id(
                        stores["archive"], agent, project, source_id
                    )
            if existing is not None:
                duplicate = True
                if "vector_id" in existing:  # matched on the archive row
                    try:
                        new_id = await _retry_turn(
                            stores, claims_step, agent, source_id,
                            existing["archive_span_id"], hides,
                        )
                    except Exception as exc:
                        # The turn is archived. The later ones must be, too.
                        logger.warning("taosmd ingest: a retry failed (%s)", exc)
                        new_id = -1
                    if new_id == -1:
                        vector_failures += 1
                    else:
                        existing["vector_id"] = new_id
                if duplicate_archive_id is None:
                    duplicate_archive_id = existing["archive_span_id"]
                    # Two row shapes can reach here. A normal ingest stores a
                    # vector row whose row id lives under "id"; when the vector
                    # store is degraded (add() returned -1) only an archive row
                    # exists, and that fallback row carries "vector_id": None.
                    if "vector_id" in existing:
                        duplicate_vector_id = existing[
                            "vector_id"
                        ]  # archive-only fallback, or the row the retry added
                    else:
                        duplicate_vector_id = existing.get("id")  # vector row
                continue

            since = _rows_from_now(stores["vector"], agent)
            span_id = await stores["archive"].record(
                "conversation",
                item,
                agent_name=agent,
                summary=safe_summary(raw_text, 80),
                project=project,
            )
            archived += 1

            text = raw_text.strip()
            if not text:
                continue

            meta = _turn_meta(item, agent, project, source_id, span_id)
            # Claims layer (additive): extract facts as claims tagged with the same
            # archive span. Stored unverified; the verify-pass checks them async.
            # Before the vector, as in ingest_batch.
            await claims_step.add(span_id, text)
            if await _add_vector(stores["vector"], text, meta, since) == -1:
                vector_failures += 1

    await claims_step.restore_pending()
    update_stats(agent, last_ingest_at=int(time.time()), data_dir=data_dir)
    result = {
        "archived": archived,
        "agent": agent,
        "project": project,
        "data_dir": stores["data_dir"],
    }
    if duplicate:
        result["duplicate"] = True
        result["archive_id"] = duplicate_archive_id
        result["vector_id"] = duplicate_vector_id
    if vector_failures:
        # Archive-first zero-loss: the archive writes stand and ingest does
        # not raise on embed failure (sqlite/redaction errors still propagate
        # by design), but the caller must be able to SEE that these turns are
        # not searchable until reconcile() re-embeds them.
        logger.warning(
            "taosmd ingest: %d/%d vector writes failed (embed backend %s); "
            "turns are archived and recoverable via reconcile",
            vector_failures,
            len(items),
            stores["vector"]._embedder_identity(),
        )
        result["vector_failures"] = vector_failures
        result["degraded"] = True
    if claims_step.failures:
        result["claim_failures"] = claims_step.failures
    return result


@_holds_stores
async def ingest_batch(
    items,
    *,
    agent: str,
    project: str | None = None,
    data_dir=None,
    pause: bool = False,
) -> dict:
    """Bulk-shelve memory chunks with idempotent re-import (#25 contract).

    The migration path for external memory stores (taOS user memory): each
    item carries its own stable ``id`` (the caller's content hash) so the
    whole batch can be re-POSTed safely -- items whose ``id`` is already
    stored are counted in ``skipped`` instead of duplicated.

    Args:
        items: List of ``{"text": str, "id": str?, "metadata": dict?}``.
            ``text`` is required per item. ``id`` is the caller's stable
            content hash, preserved as ``source_id`` in the stored metadata
            and used for dedup. ``metadata`` is preserved verbatim (e.g.
            ``collection``/``title`` for taOS user memory).
        agent: Registered agent name (e.g. ``"user-memory"``). Auto-registered
            if absent.
        project: Optional project fingerprint, as in :func:`ingest`.
        data_dir: Optional taosmd data dir (see :func:`ingest`).
        pause: Give the event loop back before each item, so that a long batch does
            not hold up everything else. Only for a caller that is the only writer
            for this agent: two calls with the same ids at once could store an item twice.

    **Entries with versions.** An item whose metadata has an ``entry_key`` is one
    version of an entry (a decision, a note, a to-do line). It then needs
    ``source_path`` and ``version`` (a whole number that grows with every
    change) in its metadata, and its ``id`` must be
    ``<source_path>#<entry_key>@<version>``. Search shows only the newest
    version for this agent, project, path and key, in whatever order they
    arrive, and none when the newest has ``"removed": true``. Every version is
    kept in the archive. A version sent again changes nothing.

    Returns:
        ``{"ingested": int, "skipped": int, "agent": str, "data_dir": str}``.
        ``ingested`` counts items that were archived AND indexed (non-empty,
        non-duplicate). ``skipped`` counts items not indexed (empty/whitespace
        text or duplicate id). All items are archived (zero-loss), including
        empty ones; duplicates are not re-archived. When one or more vector
        writes fail (embedder down), ``"vector_failures": int`` and
        ``"degraded": True`` are added: the items are safe in the archive but
        not searchable until :func:`reconcile` repairs the gap. An item sent
        again with the same id, text and project is not archived again: its
        claims and vector are tried, and it counts as ``ingested`` if the vector
        is stored, else as ``skipped`` and in ``vector_failures``. When an old
        row without an archive id has the same words, no vector is added: the
        item is ``skipped`` and not a failure. When the claims of one or more
        items could not be written, ``"claim_failures": int`` (the number of
        items) is added. It changes neither ``ingested`` nor ``degraded``.

    Raises:
        ValueError: On a structurally invalid request (bad agent, items not
            a list, an item that is not a dict or lacks a string ``text``).
            Validation runs before any write so a 400 never leaves a
            half-applied batch.
    """
    if not agent:
        raise ValueError("agent name is required")
    if not isinstance(items, list):
        raise ValueError("'items' must be a list")
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items[{i}] must be an object")
        if not isinstance(item.get("text"), str):
            raise ValueError(f"items[{i}].text (string) is required")
        if item.get("id") is not None and not isinstance(item["id"], str):
            raise ValueError(f"items[{i}].id must be a string when provided")
        if item.get("metadata") is not None and not isinstance(item["metadata"], dict):
            raise ValueError(f"items[{i}].metadata must be an object when provided")
    entry_ids = [_entry_app_id(item, project, f"items[{i}]") for i, item in enumerate(items)]

    stores = await _ensure_stores(data_dir)
    if not any(entry_ids):
        return await _ingest_items(items, entry_ids, stores, agent, project, data_dir, pause)
    # One call at a time: two that send the same version must not both save it.
    async with stores.setdefault("entries_lock", asyncio.Lock()):
        return await _ingest_items(items, entry_ids, stores, agent, project, data_dir, pause)


async def _ingest_items(
    items: list[dict], entry_ids: list[str | None], stores: dict,
    agent: str, project: str | None, data_dir, pause: bool = False,
) -> dict:
    """The writing part of :func:`ingest_batch`, for items it has checked."""
    from taosmd.agents import ensure_agent, update_stats
    from taosmd.secret_filter import redact_secrets

    ensure_agent(agent, data_dir=data_dir)

    seen = stores["vector"].existing_source_ids(agent=agent)
    archived: dict[tuple, dict] | None = None  # read once, at the first new id
    ingested = 0
    skipped = 0
    vector_failures = 0
    rows_read = False  # the vector rows were read again in this call
    claims_step = _ClaimsStep(stores, agent, "ingest_batch")
    since = _rows_from_now(stores["vector"], agent)
    for item, entry_id in zip(items, entry_ids):
        if pause:
            await asyncio.sleep(0)
        raw_text = item["text"]
        sid = item.get("id")

        # An entry can have the same id in another project, so for a version only
        # the archive tells whether it is known.
        known = bool(sid) and not entry_id and sid in seen
        earlier = None
        if entry_id:
            earlier = stores["archive"].entry_version(agent, entry_id, item["metadata"]["version"])
            if earlier:
                rows = stores["vector"].archived_rows(agent, fresh=not rows_read)
                rows_read = True
                if earlier["id"] in rows:
                    skipped += 1  # known, visible or hidden
                    continue
        elif sid and not known:
            if archived is None:
                archived = _archived_without_vector(
                    stores["archive"], stores["vector"], agent
                )
            # Only the same turn: other text under this id is still archived.
            # With a secret in it that cannot be told from the redacted text, so
            # it is archived again rather than taken for the same turn.
            if redact_secrets(raw_text)[0] == raw_text:
                earlier = archived.get((sid, raw_text, project or None))

        # Archive every item (zero-loss), but skip re-archiving duplicate ids
        if earlier is not None:
            # The archive has it, so its vector is made from what is archived.
            span_id = earlier["id"]
            raw_text = str(earlier["data"].get("content", ""))
        elif not known:
            user_md = dict(item.get("metadata") or {})
            if sid:
                user_md["source_id"] = sid
            span_id = await stores["archive"].record(
                "conversation",
                {"content": raw_text, "metadata": user_md},
                agent_name=agent,
                app_id=entry_id,
                summary=safe_summary(raw_text, 80),
                project=project,
            )
        else:
            span_id = None

        text = raw_text.strip()
        if not text:
            # Empty/whitespace items: add sid to seen so they won't be
            # re-archived on resend, then skip indexing.
            if sid:
                seen.add(sid)
            skipped += 1
            continue
        if known:
            # Duplicate non-empty item in the same batch.
            skipped += 1
            continue

        user_md = dict(item.get("metadata") or {})
        if sid:
            user_md["source_id"] = sid
        row_project = project
        if earlier is not None:
            user_md, row_project = earlier["data"]["metadata"], earlier["project"]
        meta: dict = {"agent": agent, "metadata": user_md}
        if row_project:
            meta["project"] = row_project
        # Provenance: same archive-span linkage as the single ingest path, so
        # batch-ingested rows are gate-visible and reconcile/verify can trace
        # them back to their archive row.
        if isinstance(span_id, int) and span_id >= 0:
            meta["archive_span_id"] = span_id
        # Claims layer, same as single ingest: extract facts tagged with the
        # backing archive span; stored unverified for the async verify-pass.
        # Before the vector: an item with a vector is never looked at again. An
        # item sent again repeats this, which adds only what is missing.
        await claims_step.add(span_id, text)
        if earlier is not None and not _may_add_vector(
            stores["vector"], agent, earlier["data"]
        ):
            seen.add(sid)
            skipped += 1
            continue
        stored = await _add_vector(stores["vector"], text, meta, since) != -1
        if not stored:
            vector_failures += 1
        if earlier is not None:
            seen.add(sid)
            if stored:
                ingested += 1
            else:
                skipped += 1
            continue
        if sid:
            seen.add(sid)
        ingested += 1

    if any(entry_ids):
        await _settle_entries(stores, agent, sorted({e for e in entry_ids if e}))
    await claims_step.restore_pending()
    if ingested:
        update_stats(agent, last_ingest_at=int(time.time()), data_dir=data_dir)
    result = {
        "ingested": ingested,
        "skipped": skipped,
        "agent": agent,
        "data_dir": stores["data_dir"],
    }
    if vector_failures:
        # Archive-first zero-loss: the archive writes stand and the batch does
        # not raise on embed failure (sqlite/redaction errors still propagate
        # by design), but the caller must be able to SEE that these items are
        # not searchable until reconcile() re-embeds them.
        logger.warning(
            "taosmd ingest_batch: %d/%d vector writes failed (embed backend %s); "
            "items are archived and recoverable via reconcile",
            vector_failures,
            len(items),
            stores["vector"]._embedder_identity(),
        )
        result["vector_failures"] = vector_failures
        result["degraded"] = True
    if claims_step.failures:
        result["claim_failures"] = claims_step.failures
    return result


def _with_place(hits: list[dict]) -> list[dict]:
    """Number the hits, best first. ``confidence`` measures each hit alone, not the order."""
    for place, hit in enumerate(hits, 1):
        hit["place"] = place
    return hits


async def _with_code(
    hits: list[dict], query: str, agent: str, collections: list[str] | None, limit: int, data_dir,
    collections_only: bool,
) -> list[dict]:
    """``hits`` with the source code of the granted collections mixed in.

    Scores of the two searches are different measures, so they take turns. In a
    search of collections only, code goes first when its best hit holds every code
    name in the query. Next to conversation memory almost every question shares some
    word with some code, so there code goes first only for a clear code name.
    Otherwise the best memory stays first, and from the second place on code goes
    before a memory only when it holds more of the query's words.
    """
    granted = _granted_collections(agent, collections, data_dir)
    if not granted:
        return hits
    from taosmd import code_index  # noqa: PLC0415

    try:
        rows = await asyncio.to_thread(
            code_index.search, _resolve_data_dir(data_dir), granted, query, limit
        )
    except Exception as exc:  # noqa: BLE001 - as in retrieval: one source never fails a search
        logger.warning("taosmd search: the code index could not be read: %s", type(exc).__name__)
        return hits
    code = [{
        "text": r["text"],
        "source": "code",
        "timestamp": r["indexed_at"],
        "confidence": round(r["share"], 4),
        "score_kind": "bm25-rank",
        "metadata": {
            "collection_id": r["collection_id"],
            "agent": r["collection_id"],
            "source": "collection",
            "file_path": r["file_path"],
            "file_hash": r["file_hash"],
            "symbol": r["symbols"].split(" ")[0],
            "symbols": r["symbols"].split(),
            "line_start": r["line_start"],
            "line_end": r["line_end"],
            "language": r["language"],
            "exact_name": r["exact"],
            "indexed_at": r["indexed_at"],
            "as_of": r["indexed_at"],
            "is_current": True,
        },
    } for r in rows]
    code_first = bool(rows) and rows[0]["exact"] and (
        collections_only or code_index.is_code_name_query(query, rows[0]["symbols"].split())
    )
    if collections_only or code_first:
        first, second = (code, hits) if code_first else (hits, code)
        return [h for pair in zip_longest(first, second) for h in pair if h is not None][:limit]
    share = functools.partial(code_index.word_share, query)
    waiting = [(share(f"{h['metadata']['file_path']} {h['text']}"), h) for h in code]
    mixed, turn = [], False
    for hit in hits:
        if turn and waiting and waiting[0][0] > share(hit["text"]):
            mixed.append(waiting.pop(0)[1])
        mixed.append(hit)
        turn = True
    return (mixed + [h for _, h in waiting])[:limit]


async def _attach_and_gate_claims(
    hits: list[dict], claim_store, mode: str, vmem=None
) -> list[dict]:
    """Attach each hit's backing-claim status (looked up by its source archive
    span) and apply the recall gate. ``mode`` "off" is a no-op passthrough.

    Operates on formatted hits (which carry ``confidence``); the pure gate sorts
    by ``score``, so a transient ``score`` mirror of ``confidence`` is set for
    the gate and stripped afterward, leaving the hit contract clean. The store
    lookup runs only when the gate is on.

    In mode "strict" a turn whose claims could not be written yet (``vmem`` knows
    which) counts as unverified when its text has a fact, as it will once they are.
    """
    if mode == "off" or not hits:
        return hits
    from taosmd.claims.extract import claims_from_text  # noqa: PLC0415
    from taosmd.claims.gate import apply_claims_gate  # noqa: PLC0415

    span_lists = []
    for h in hits:
        span = (h.get("metadata") or {}).get("archive_span_id")
        span_lists.append([span] if isinstance(span, int) else [])
    all_spans = sorted({s for spans in span_lists for s in spans})
    # The waiting turns first: a restore clears them only after it wrote the claims.
    pending: set[int] = set()
    if mode == "strict" and vmem is not None:
        try:
            pending = {span for span, _ in vmem.claims_pending()}
        except sqlite3.Error as exc:
            logger.warning("cannot read which turns still lack claims, strict recall may show them: %s", exc)
    status_by_span: dict[int, str] = {}
    if all_spans:
        status_by_span = await claim_store.statuses_for_spans(all_spans)
    for h, spans in zip(hits, span_lists):
        span = spans[0] if spans else None
        status = status_by_span.get(span)
        if status is None and span in pending and claims_from_text(h.get("text") or "", span):
            status = "unverified"
        h["claim_status"] = status
        h["score"] = h.get("confidence", 0.0)
    gated = apply_claims_gate(hits, mode=mode)
    for h in gated:
        h.pop("score", None)
        h.pop("claim_status", None)
    return gated


def _format_hit(hit: dict) -> dict:
    """Reshape a retrieve() hit into the agent-rules contract shape.

    Confidence is taken from the underlying source score (cosine
    similarity for vector hits, KG confidence, etc) rather than the RRF
    rank score, since the agent-rules threshold (``< 0.6``) reads in the
    0-1 similarity range. Timestamp is read from user metadata or the
    underlying row's ``created_at`` / ``timestamp`` field.
    """
    md = hit.get("metadata", {}) or {}
    # Unwrap to the innermost user metadata. Depending on the path a hit's
    # metadata is nested differently: the BM25 path passes the row metadata
    # (one ``metadata`` level for batch rows), while the full retrieval path
    # wraps the row metadata in a result envelope (two levels). Descending
    # until there is no further ``metadata`` dict gives both paths the same
    # user-metadata contract (e.g. collection hits expose ``file_path``).
    #
    # Provenance fields live on the envelope levels, not in the user metadata,
    # so they are captured on the way down and re-attached to the formatted
    # hit: the prefer_verified claims gate reads ``archive_span_id`` off the
    # formatted metadata, and stripping it would blind the gate for batch
    # rows (a contradicted-claim row would survive recall). Innermost
    # envelope wins; an explicit user key of the same name is never clobbered.
    preserved: dict = {}
    user_md = md
    while isinstance(user_md, dict) and isinstance(user_md.get("metadata"), dict):
        for key in ("archive_span_id", "agent", "project"):
            if key in user_md:
                preserved[key] = user_md[key]
        user_md = user_md["metadata"]
    if isinstance(user_md, dict):
        user_md = dict(user_md)  # copy: never mutate the stored row metadata
        for key, value in preserved.items():
            user_md.setdefault(key, value)
        # Warn (not assert) if critical provenance keys were lost during
        # unwrap. A bare assert is stripped under ``-O`` and would convert a
        # metadata-shape anomaly into a 500 on the search request path.
        for key in ("archive_span_id", "agent", "project"):
            if key in (md or {}) and key not in user_md:
                logger.warning(
                    "_format_hit lost critical key %r during metadata unwrap",
                    key,
                )

    timestamp = (
        user_md.get("timestamp")
        if isinstance(user_md, dict) and user_md.get("timestamp") is not None
        else (md.get("created_at") if isinstance(md, dict) else None)
        or (md.get("timestamp") if isinstance(md, dict) else None)
        or 0
    )

    # Collection doc-currency metadata lives in the inner user-metadata dict
    # (that is how ingest_folder's chunk_md stores it), so read from user_md
    # after the unwrap, not from the outer envelope.
    # is_current is False for superseded/history rows (hidden_by set);
    # always True on the default active-recall path.
    # as_of is the indexing timestamp: indexed_at (float epoch) or the
    # row's created_at/timestamp, coerced to float for a single type.
    # is_past_review is True only when review_by is present and overdue.
    if isinstance(user_md, dict):
        is_current = not (isinstance(md, dict) and "hidden_by" in md)
        as_of = user_md.get("indexed_at")
        if as_of is None:
            as_of = timestamp
        try:
            as_of = float(as_of)
        except (TypeError, ValueError):
            logger.warning(
                "taosmd: could not convert as_of %r to float, defaulting to 0.0",
                as_of,
            )
            as_of = 0.0
        review_by = user_md.get("review_by")
        has_review_by = review_by is not None
        if has_review_by and not isinstance(review_by, str):
            logger.warning(
                "taosmd: review_by %r is not a string, is_past_review defaults to False",
                review_by,
            )
        is_past_review = (
            has_review_by
            and isinstance(review_by, str)
            and review_by < time.strftime("%Y-%m-%d")
        )

        user_md["is_current"] = is_current
        user_md["as_of"] = as_of
        if has_review_by:
            user_md["is_past_review"] = is_past_review
        # doc_id / version / review_by are already in user_md when present;
        # no extraction needed. Only superseded_by comes from the envelope.
        if isinstance(md, dict) and "hidden_by" in md:
            user_md["superseded_by"] = md["hidden_by"]

    confidence = (
        md.get("similarity")
        if isinstance(md, dict) and md.get("similarity") is not None
        else hit.get("source_score")
    )

    # Cross-encoder reranking (see taosmd.cross_encoder) attaches a
    # ``cross_encoder_score`` to each hit inside retrieve(). It lives on the
    # hit envelope, not in row metadata, so the reshape below would silently
    # drop it (issue #645): consumers could not tell whether reranking ran.
    # The score is a relevance LOGIT (unbounded, not 0-1), so it is exposed
    # as its own field rather than folded into ``confidence`` -- confidence
    # deliberately stays the pre-rerank cosine similarity that the
    # agent-rules ``< 0.6`` threshold reads in the 0-1 range.
    if confidence is None:
        confidence_out = 0.0
    else:
        confidence_out = round(float(confidence), 4)
    score_kind = hit.get("score_kind")
    if score_kind is None:
        if confidence is None:
            score_kind = "none"
        else:
            source = hit.get("source", "unknown")
            if source == "kg":
                score_kind = "graph"
            elif source == "vector":
                score_kind = "cosine"
            elif source == "archive":
                score_kind = "bm25-rank"
            else:
                score_kind = "none"
    out = {
        "text": hit.get("text", ""),
        "source": hit.get("source", "unknown"),
        "timestamp": timestamp,
        "confidence": confidence_out,
        "score_kind": score_kind,
        "metadata": user_md if isinstance(user_md, dict) else {},
    }
    ces = hit.get("cross_encoder_score")
    if ces is not None:
        try:
            ces = round(float(ces), 4)
        except (TypeError, ValueError):
            logger.warning(
                "_format_hit: cross_encoder_score %r is not numeric, dropping",
                ces,
            )
            ces = None
    if ces is not None:
        out["cross_encoder_score"] = ces
        out["metadata"]["rerank_score"] = ces
    else:
        # A client-supplied metadata.rerank_score must not masquerade as a
        # rerank signal when no valid cross-encoder score exists (CodeRabbit
        # review on #646). Drop it so absence of the field means "not reranked".
        if "rerank_score" in out["metadata"]:
            out["metadata"] = dict(out["metadata"])
            out["metadata"].pop("rerank_score", None)
    return out


def _apply_runtime_overrides(recipe_retrieval: dict, overrides: dict) -> dict:
    """Overlay persisted runtime controls on a recipe's retrieval config.

    The recipe is the baseline; a control overrides it only when explicitly set
    (see :func:`taosmd.config.get_runtime_overrides`). ``reranker`` "off" maps to
    the recipe's "none"; ``adjacent_turns`` maps to ``adjacent_neighbors``. The
    recipe object is never mutated (a copy is returned).
    """
    rc = dict(recipe_retrieval)
    if "reranker" in overrides:
        rc["reranker"] = (
            "none" if overrides["reranker"] == "off" else overrides["reranker"]
        )
    if "fusion" in overrides:
        rc["fusion"] = overrides["fusion"]
    if "adjacent_turns" in overrides:
        rc["adjacent_neighbors"] = int(overrides["adjacent_turns"])
    if "graph_expansion" in overrides:
        rc["graph_expansion"] = int(overrides["graph_expansion"])
    return rc


def _granted_collections(agent: str, collections: list[str] | None, data_dir) -> list[str]:
    """The ids in ``collections`` that ``agent`` holds a grant for.

    Unknown, archived and ungranted ones are left out silently, so a caller
    cannot probe for their existence.
    """
    if not collections:
        return []
    from taosmd.collections import CollectionNotFoundError, CollectionStore  # noqa: PLC0415

    cstore = CollectionStore(_resolve_data_dir(data_dir))
    try:
        granted: list[str] = []
        for cid in collections:
            if not isinstance(cid, str) or not cid:
                continue
            try:
                col = cstore.get(cid)
            except CollectionNotFoundError:
                continue
            if col["status"] == "archived" or not cstore.has_grant(agent, cid):
                continue
            granted.append(cid)
        return granted
    finally:
        cstore.close()


def _resolve_search_agents(
    agent: str,
    project: str | None,
    also_include: list[str] | None,
    collections: list[str] | None,
    collections_only: bool,
    data_dir,
) -> list[str] | None:
    """Resolve the agent namespaces one search may read.

    The single place where owner, project, cross-agent and collection-grant
    scoping is decided. :func:`search` and :func:`taosmd.answer_context` both
    call it, so the two cannot drift apart. Returns ``None`` when the request
    can match nothing (``collections_only`` with no granted collection).
    """
    # Build the list of agent names to search across.
    # When project + also_include are set, we search the calling agent
    # plus any explicitly included agents within the same project.
    search_agents = [agent]
    if project and also_include:
        for name in also_include:
            if name != agent:
                search_agents.append(name)

    # Collection scoping: content rows live under the collection id as their
    # agent namespace, so granting search access is just extending the
    # search_agents list. Grants are enforced per requesting agent.
    if collections:
        granted = _granted_collections(agent, collections, data_dir)
        if collections_only:
            if not granted:
                return None
            search_agents = granted
        else:
            search_agents.extend(granted)
    elif collections_only:
        return None
    return search_agents


@_holds_stores
async def search(
    query: str,
    *,
    agent: str,
    project: str | None = None,
    also_include: list[str] | None = None,
    limit: int = 5,
    mode: str | None = None,
    prefer_verified: str | None = None,
    collections: list[str] | None = None,
    collections_only: bool = False,
    min_candidates: int | None = None,
    data_dir=None,
) -> list[dict]:
    """Search the librarian's shelves for passages relevant to ``query``.

    Returns ranked hits in the agent-rules contract shape with explicit
    ``source``, ``timestamp``, and ``confidence`` fields. If the top hit
    has ``confidence < 0.6`` per the rules block, agents should treat it
    as "she didn't find anything" rather than invent.

    Args:
        query: The search query.
        agent: Registered agent name. Auto-registered if absent.
        project: Optional project fingerprint. When set, only memories
            tagged with this project are returned (scoped search).
            Use ``taosmd.project.get_project_id()`` for automatic detection.
        also_include: Optional list of additional agent names whose
            memories should be included in the search results (cross-agent
            reads). Only effective when ``project`` is also set.
        limit: Maximum number of hits to return.
        mode: Optional retrieval mode. ``"bm25"`` skips query embedding and
            recipe resolution entirely and returns BM25-only hits (the #25
            user-memory contract: keyword search-as-you-type, sub-300ms).
            Default ``None`` is the full recipe-driven retrieval path.
        collections: Optional list of collection ids whose indexed content
            should be searched alongside conversation memory. Grants are
            enforced per requesting agent: a collection the agent holds no
            grant for (or that is archived) contributes no hits. Collection
            hits carry ``collection_id``, ``file_path``, and ``source`` in
            their metadata; source code (``source: "code"``) also ``symbol``,
            ``line_start``, ``line_end`` and ``language``.
        collections_only: When True (with ``collections``), restrict the
            search to the granted collections and exclude conversation
            memory. Returns ``[]`` when no requested collection is granted.
        min_candidates: Optional floor for the per-source candidate pool. The
            recipe's ``candidate_top_k`` caps how many vector hits a search can
            return, whatever ``limit`` says; a caller that wants a large
            ``limit`` (``answer_context``) passes it here so the pool is not
            smaller than the result it asked for. The recipe value is never
            lowered. ``None`` (default) leaves search exactly as it was.
        data_dir: Optional taosmd data dir (see :func:`ingest`).
    """
    if not agent:
        raise ValueError("agent name is required")
    if mode not in (None, "", "bm25"):
        raise ValueError(f"unsupported search mode: {mode!r} (supported: 'bm25')")
    if not query:
        return []

    # Resolve the recall gate from the persisted controls when the caller did
    # not pass one explicitly. The gate ships on by default (prefer_verified);
    # a per-call argument always overrides the stored control.
    from taosmd import config as _config  # noqa: PLC0415

    if prefer_verified is None:
        prefer_verified = _config.get_controls(data_dir).get(
            "prefer_verified", "prefer_verified"
        )

    stores = await _ensure_stores(data_dir)

    from taosmd.retrieval import retrieve as _retrieve
    from taosmd import recipes as _recipes  # noqa: PLC0415
    # A read never registers the agent or stores a recipe for it: the recipe is
    # resolved in memory below. Registration belongs to the write paths.

    search_agents = _resolve_search_agents(
        agent,
        project,
        also_include,
        collections,
        collections_only,
        data_dir,
    )
    if search_agents is None:
        return []

    if mode == "bm25":
        # BM25-only path: no embed call, no recipe/reranker resolution. Hits
        # come straight off the vector store's BM25 index in the same
        # contract shape as the full path.
        raw = await stores["vector"].search_bm25(
            query, limit=limit, project=project, search_agents=search_agents
        )
        hits = []
        for h in raw:
            md = dict(h.get("metadata") or {})
            md.setdefault("created_at", h.get("created_at"))
            hits.append(
                _format_hit(
                    {
                        "text": h.get("text", ""),
                        "source": "vector",
                        "source_score": h.get("similarity", 0.0),
                        "metadata": md,
                        "score_kind": "bm25-rank",
                    }
                )
            )
        return _with_place(await _with_code(await _attach_and_gate_claims(
            hits, stores.get("claims"), prefer_verified, stores["vector"]
        ), query, agent, collections, limit, data_dir, collections_only))

    # Resolve the active recipe (per-agent -> global default -> recommend()[0])
    # and map its retrieval knobs onto the retrieve() call below. The recipe is
    # the baseline; persisted runtime controls (dashboard / PUT /controls) then
    # override reranker, fusion, and adjacency for this query.
    recipe, implied_librarian = _recipes.resolve_recipe_in_memory(
        agent, data_dir=data_dir
    )
    # With no stored recipe, retrieval's fan-out comes from the librarian block
    # applying the recipe would have stored (nothing is stored on a read).
    from taosmd.agents import fanout_for_librarian, has_custom_fanout  # noqa: PLC0415

    fanout_k = None
    if implied_librarian is not None and not has_custom_fanout(
        agent, data_dir=data_dir
    ):
        fanout_k = fanout_for_librarian(implied_librarian)
    rc = _apply_runtime_overrides(
        recipe.retrieval, _config.get_runtime_overrides(data_dir)
    )

    # Build the reranker the recipe asks for; degrade (not block) when absent.
    reranker = None
    degraded = None
    if rc.get("reranker") == "bge-v2-m3":
        from taosmd.cross_encoder import get_cached_reranker  # noqa: PLC0415
        from taosmd import generator_profiles as _gp  # noqa: PLC0415
        # Resolve the reranker path once under the served data dir and pass the
        # same resolved path to the loader and setup, so they never look in
        # different directories.
        ce_path = _gp.resolve_reranker_path(data_dir=stores["data_dir"])
        ce = get_cached_reranker(onnx_path=ce_path, data_dir=stores["data_dir"])
        if ce.available:
            reranker = ce
        else:
            # Kick off a progress-reporting download in the background; this
            # one search runs without the reranker rather than blocking.
            _recipes.ensure_reranker_model(onnx_path=ce_path, block=False)
            degraded = "reranker-downloading"

    # per-agent fanout (recipe-derived via librarian.fanout) governs retrieval breadth; recipe.retrieval.candidate_top_k sets the pre-rerank pool. retrieval.limit is advisory in SP1.
    effective_limit = limit

    raw = await _retrieve(
        query,
        sources={
            "vector": stores["vector"],
            "kg": stores["kg"],
            "archive": stores["archive"],
        },
        strategy=rc.get("strategy", "thorough"),
        agent=agent,
        agent_name=agent,
        limit=effective_limit,
        reranker=reranker,
        adjacent_neighbors=rc.get("adjacent_neighbors", 0),
        graph_expansion=rc.get("graph_expansion", 0),
        fusion=rc.get("fusion", "boost"),
        candidate_top_k=(
            max(rc["candidate_top_k"], min_candidates)
            if min_candidates and rc.get("candidate_top_k")
            else rc.get("candidate_top_k")
        ),
        project=project,
        search_agents=search_agents,
        data_dir=data_dir,
        fanout_k=fanout_k,
    )
    hits = [_format_hit(hit) for hit in raw]
    if degraded and hits:
        hits[0].setdefault("metadata", {})["recipe_degraded"] = degraded
    return _with_place(await _with_code(await _attach_and_gate_claims(
        hits, stores.get("claims"), prefer_verified, stores["vector"]
    ), query, agent, collections, limit, data_dir, collections_only))


async def list_projects(*, data_dir=None) -> list[dict]:
    """List all projects that have stored memories.

    Returns a list of dicts with project_id, agent count, and last activity.
    Useful for discovery when an agent doesn't know which project it's in.

    Returns:
        ``[{"project_id": str, "agents": [str], "last_ingest": float}]``
    """
    stores = await _ensure_stores(data_dir)

    rows = (
        stores["archive"]
        ._conn.execute(
            "SELECT project, agent_name, MAX(timestamp) as last_ts "
            "FROM archive_index WHERE project IS NOT NULL "
            "GROUP BY project, agent_name ORDER BY last_ts DESC"
        )
        .fetchall()
    )

    projects: dict[str, dict] = {}
    for row in rows:
        pid = row["project"]
        if pid not in projects:
            projects[pid] = {"project_id": pid, "agents": [], "last_ingest": 0}
        if row["agent_name"] and row["agent_name"] not in projects[pid]["agents"]:
            projects[pid]["agents"].append(row["agent_name"])
        if row["last_ts"] and row["last_ts"] > projects[pid]["last_ingest"]:
            projects[pid]["last_ingest"] = row["last_ts"]

    return list(projects.values())


#: Reserved namespace for the human's own memory (share-to-collect + ambient
#: capture write here). Distinct from each AI agent's working-memory namespace.
USER_NAMESPACE = "user"


def _scope_agent(scope: str | None) -> str | None:
    """Resolve a dashboard scope to an agent filter (None means all namespaces)."""
    return None if scope in (None, "", "all") else scope


def _catalog_stats(data_dir: str) -> dict:
    """Read-only total_sessions from ``<data_dir>/session-catalog.db``.

    Reports zeros and never creates the file when it is absent. Opens the
    existing SQLite file read-only (mode=ro) so GET /stats never changes the
    file itself; SQLite can still leave -wal and -shm files beside it.
    """
    db_path = Path(data_dir) / "session-catalog.db"
    if not db_path.is_file():
        return {"total_sessions": 0}
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            total = conn.execute("SELECT COUNT(*) as n FROM sessions").fetchone()["n"]
        finally:
            conn.close()
        return {"total_sessions": int(total)}
    except Exception:
        logger.warning("taosmd: catalog stats failed for %s", db_path, exc_info=True)
        return {"total_sessions": 0}


def _crystals_stats(data_dir: str) -> dict:
    """Read-only crystal counts from ``<data_dir>/crystals.db``.

    Reports zeros and never creates the file when it is absent. Opens the
    existing SQLite file read-only (mode=ro) so GET /stats never changes the
    file itself; SQLite can still leave -wal and -shm files beside it.
    """
    db_path = Path(data_dir) / "crystals.db"
    if not db_path.is_file():
        return {"total_crystals": 0, "with_lessons": 0}
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN lessons != '[]' THEN 1 ELSE 0 END) AS with_lessons "
                "FROM crystals"
            ).fetchone()
            total = row["total"]
            with_lessons = row["with_lessons"] or 0
        finally:
            conn.close()
        return {"total_crystals": int(total), "with_lessons": int(with_lessons)}
    except Exception:
        logger.warning("taosmd: crystals stats failed for %s", db_path, exc_info=True)
        return {"total_crystals": 0, "with_lessons": 0}


def _vector_file_stats(data_dir: str) -> dict:
    """Read-only row count from ``<data_dir>/vector-memory.db``.

    For a caller that holds no vector store. Reports zero and never creates
    the file when it is absent.
    """
    db_path = Path(data_dir) / "vector-memory.db"
    if not db_path.is_file():
        return {"count": 0}
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            count = conn.execute("SELECT COUNT(*) FROM vector_memory").fetchone()[0]
        finally:
            conn.close()
        return {"count": int(count)}
    except Exception:
        logger.warning("taosmd: vector stats failed for %s", db_path, exc_info=True)
        return {"count": 0}


async def store_stats(*, stores: dict, data_dir: str, arc_stats: dict | None = None) -> dict:
    """Per-store counts from stores the caller already holds.

    This is the ``stores`` block of :func:`dashboard_stats` (``GET /stats``)
    for a caller that keeps its own stores, such as a controller with a single
    archive writer. It opens no store of its own.

    Args:
        stores: May hold ``kg``, ``vector`` and ``archive`` (initialised
            stores). All are optional and other keys are ignored.
        data_dir: The directory holding ``session-catalog.db``, ``crystals.db``
            and, when ``stores`` has no ``vector``, ``vector-memory.db``. They
            are opened read-only and never created.
        arc_stats: The result of the archive's ``stats()`` if the caller
            already has it, so it is not read twice.

    Returns:
        ``{"kg", "vector", "archive", "catalog", "crystals"}``. A ``kg`` or
        ``archive`` missing from ``stores``, and a missing file, report zeros
        without a warning. A store or file that is there but cannot be read
        reports zeros and logs a warning.
    """
    kg_block = {"entities": 0, "triples": 0, "active_triples": 0}
    kg = stores.get("kg")
    if kg is not None:
        try:
            kg_s = await kg.stats()
            kg_block = {
                "entities": int(kg_s.get("entities", 0)),
                "triples": int(kg_s.get("triples", 0)),
                "active_triples": int(kg_s.get("active_triples", 0)),
            }
        except Exception:
            logger.warning("taosmd: kg stats failed", exc_info=True)

    vector = stores.get("vector")
    if vector is None:
        vector_block = _vector_file_stats(data_dir)
    else:
        vector_block = {"count": 0}
        try:
            vector_s = await vector.stats()
            vector_block = {"count": int(vector_s.get("count", 0))}
        except Exception:
            logger.warning("taosmd: vector stats failed", exc_info=True)

    archive_block = {"total_events": 0, "disk_usage_mb": 0.0}
    archive = stores.get("archive")
    if arc_stats is None and archive is not None:
        try:
            arc_stats = await archive.stats()
        except Exception:
            logger.warning("taosmd: archive stats failed", exc_info=True)
    if arc_stats is not None:
        archive_block = {
            "total_events": int(arc_stats.get("total_events", 0)),
            "disk_usage_mb": float(arc_stats.get("disk_usage_mb", 0.0)),
        }

    return {
        "kg": kg_block,
        "vector": vector_block,
        "archive": archive_block,
        "catalog": _catalog_stats(data_dir),
        "crystals": _crystals_stats(data_dir),
    }


def _vector_stats(vmem, agent: str | None) -> dict:
    """The ``vectors`` block of :func:`dashboard_stats`."""
    agents = {
        name: n for name, n in vmem.unclear_hidden().items() if agent in (None, name)
    }
    total = sum(agents.values())
    return {
        "state": vmem.vector_state,
        "unclear_hidden": total,
        "agents": agents,
        "message": (
            f"{total} turn(s) have the same words as a memory hidden by an early version "
            "and were left out of vector search; see `taosmd supersede --list-hidden`, "
            "restore the hidden row, then run `taosmd reindex` again."
        ) if total else "",
    }


async def dashboard_stats(*, scope: str | None = None, data_dir=None) -> dict:
    """Aggregate read-only dashboard stats over the existing stores.

    Counts are derived from the archive (the per-install source of truth) and
    the claims store, so a fresh install returns zeros rather than an error.
    ``scope`` filters the per-agent fields to one agent (or the ``user``
    namespace); the default ``all`` aggregates every namespace.

    Returns an additional top-level ``stores`` block with per-store counts
    (``kg``, ``vector``, ``archive``, ``catalog``, ``crystals``) so the taOS
    Memory app can render one tile per store. ``scope`` does not filter
    ``stores``: it always reports whole-store counts, regardless of the
    ``?scope=`` parameter. A missing catalog or crystals database reports
    zeros and is never created by this call.
    """
    stores = await _ensure_stores(data_dir)
    arc = stores["archive"]
    agent = _scope_agent(scope)
    arc_stats = await arc.stats()
    total = await arc.scoped_total(agent)
    growth = await arc.daily_counts(days=30, agent=agent)
    recent = await arc.recent(limit=10, agent=agent)
    top_agents = await arc.top_by("agent_name", limit=5)
    top_projects = await arc.top_by("project", limit=5, agent=agent)
    agents_n = 1 if agent is not None else await arc.distinct_agents()

    claims = stores.get("claims")
    rate = await claims.rate() if claims is not None else {}
    supported = int(rate.get("supported", 0))
    unverified = int(rate.get("unverified", 0))
    flagged = (
        int(rate.get("partial", 0))
        + int(rate.get("unsupported", 0))
        + int(rate.get("contradicted", 0))
    )

    projects = await list_projects(data_dir=data_dir)

    # Temporal extent of the knowledge graph, so the Explorer's time-travel
    # scrubber knows its [earliest, now] range without a second round trip.
    kg = stores.get("kg")
    span = (
        await kg.time_span()
        if kg is not None
        else {"earliest": None, "now": time.time()}
    )

    # Semantic categories of the memories in scope. upgrade-path: classify at
    # ingest (librarian LLM when enriched, KG types where the graph is rich) and
    # GROUP BY a stored category; for now classify recent texts at read time,
    # capped so a very large store stays responsive.
    from taosmd import categories as _categories  # noqa: PLC0415

    mem_rows = await arc.list_memories(agent=agent, limit=2000)
    categories = _categories.category_counts(m["text"] for m in mem_rows)

    return {
        "scope": scope or "all",
        "memories": {
            "total": total,
            "disk_mb": arc_stats.get("disk_usage_mb", 0),
        },
        "agents": agents_n,
        "projects": len(projects),
        "earliest": span["earliest"],
        "now": span["now"],
        "growth": growth,
        "verification": {
            "supported": supported,
            "unverified": unverified,
            "flagged": flagged,
            "hallucination_rate": float(rate.get("hallucination_rate", 0.0)),
        },
        "categories": categories,
        # Whole store, whatever the scope: counts and times only.
        "sealing": arc.sealing_summary(),
        "vectors": _vector_stats(stores["vector"], agent),
        "claims_pending": len(stores["vector"].claims_pending(agent)),
        "top_agents": top_agents,
        "top_projects": top_projects,
        "recent_activity": recent,
        "stores": await store_stats(
            stores=stores, data_dir=stores["data_dir"], arc_stats=arc_stats
        ),
    }


async def list_memories(
    *, scope: str | None = None, limit: int = 50, data_dir=None
) -> list[dict]:
    """Recent archived memories for the dashboard browse view.

    ``scope`` is ``all`` (every namespace), ``user`` (the reserved personal
    namespace), or a specific agent name. Returns ``{text, agent, kind, ts}``.
    """
    stores = await _ensure_stores(data_dir)
    return await stores["archive"].list_memories(agent=_scope_agent(scope), limit=limit)


async def graph(*, limit: int = 300, as_of: float | None = None, data_dir=None) -> dict:
    """The knowledge-graph nodes and edges for the Explorer view (read-only).

    ``as_of`` (unix seconds) reconstructs the graph as it stood at that instant
    for the time-travel scrubber; ``None`` (default) returns the current graph.
    """
    stores = await _ensure_stores(data_dir)
    return await stores["kg"].graph(limit=limit, as_of=as_of)


async def graph_activations(
    *, since: float | None = None, window: float = 60.0, limit: int = 100, data_dir=None
) -> dict:
    """Entities the retrieve path recalled recently, for the live-recall pulse.

    ``since`` is a unix time; when omitted it defaults to the last ``window``
    seconds. Returns ``{activations: [{id, last_accessed_at}], now}`` so the
    client can poll forward. Read-only.
    """
    stores = await _ensure_stores(data_dir)
    cutoff = since if since is not None else (time.time() - window)
    items = await stores["kg"].activations(since=cutoff, limit=limit)
    return {"activations": items, "now": time.time()}


async def list_shelves(*, project: str, data_dir=None) -> list[dict]:
    """List all agent shelves within a specific project.

    Returns agent names, fact counts, and last activity for the given project.
    Use this to discover what other agents have memories for a project before
    using ``also_include`` in ``search()``.

    Args:
        project: The project fingerprint to query.

    Returns:
        ``[{"agent": str, "facts": int, "last_ingest": float}]``
    """
    stores = await _ensure_stores(data_dir)

    rows = (
        stores["archive"]
        ._conn.execute(
            "SELECT agent_name, COUNT(*) as cnt, MAX(timestamp) as last_ts "
            "FROM archive_index WHERE project = ? "
            "GROUP BY agent_name ORDER BY last_ts DESC",
            (project,),
        )
        .fetchall()
    )

    return [
        {
            "agent": row["agent_name"] or "unknown",
            "facts": row["cnt"],
            "last_ingest": row["last_ts"],
        }
        for row in rows
    ]


async def list_pending_decisions(
    *,
    limit: int = 20,
    subject: str | None = None,
    data_dir=None,
) -> list[dict]:
    """Return unresolved KG-update decisions deferred by the librarian.

    Per the agent-rules contract: call this at the start of every session
    and surface any pending decisions to the user before answering their
    first non-trivial question. Never silently auto-resolve; the queue
    exists because automatic resolution was the wrong call.
    """
    from pathlib import Path
    from taosmd.pending_decisions import PendingDecisionsStore

    resolved = Path(_resolve_data_dir(data_dir))
    store = PendingDecisionsStore(db_path=resolved / "knowledge-graph.db")
    await store.init()
    try:
        return await store.list_pending(subject=subject, limit=limit)
    finally:
        await store.close()


async def resolve_pending_decision(
    pending_id: str,
    *,
    action: str,
    note: str = "",
    data_dir=None,
) -> dict:
    """Resolve a pending decision with the user's explicit choice.

    ``action`` is one of ``accept`` / ``reject`` / ``modify``. ``accept``
    invokes the matching KG mutation (e.g. invalidate the old triple +
    write the new one for a contradiction). ``reject`` records the
    resolution without touching the KG. ``modify`` records the resolution
    and leaves any KG-side adjustment to the caller (a future agent UI
    can offer free-form edits before re-writing).

    Returns ``{ok: bool, applied_kg: bool, resolution: str}``.
    """
    from pathlib import Path
    from taosmd.pending_decisions import PendingDecisionsStore
    from taosmd.knowledge_graph import TemporalKnowledgeGraph

    if action not in {"accept", "reject", "modify"}:
        raise ValueError(f"action must be accept|reject|modify, got {action!r}")
    resolution = {"accept": "accepted", "reject": "rejected", "modify": "modified"}[
        action
    ]
    resolved_data_dir = Path(_resolve_data_dir(data_dir))
    kg_path = resolved_data_dir / "knowledge-graph.db"

    store = PendingDecisionsStore(db_path=kg_path)
    await store.init()
    try:
        decision = await store.get(pending_id)
        if decision is None:
            return {"ok": False, "applied_kg": False, "resolution": resolution}

        applied_kg = False
        if (
            resolution == "accepted"
            and decision["suggested_action"] == "invalidate_old_add_new"
        ):
            kg = TemporalKnowledgeGraph(db_path=kg_path)
            await kg.init()
            try:
                # Only the typed triple is invalidated. The vector layer is
                # left alone: a triple records no link to its source row, and
                # hiding rows by the old value's text hid unrelated memories.
                for old_id in decision["old_triple_ids"]:
                    await kg.invalidate(old_id)
                await kg.add_triple(
                    subject=decision["subject"],
                    predicate=decision["predicate"],
                    obj=decision["new_object"],
                    confidence=decision["new_triple_confidence"],
                    source=decision["source"],
                )
                applied_kg = True
            finally:
                await kg.close()

        ok = await store.resolve(pending_id, resolution=resolution, note=note)
        return {"ok": ok, "applied_kg": applied_kg, "resolution": resolution}
    finally:
        await store.close()


def _stored_text(data: dict) -> str:
    """An archived turn's words as its vector row stores them."""
    from taosmd.secret_filter import redact_secrets  # noqa: PLC0415

    return redact_secrets(str(data.get("content", "")).strip())[0]


def _settling(turns: list[tuple[dict, dict]]) -> list[tuple[int, str, str | None]]:
    """Archived turns as :meth:`VectorMemory.settle_visible` takes them."""
    return [
        (row["id"], _stored_text(data), row.get("project") or None)
        for data, row in turns
    ]


def _hidden_turns(
    turns: list[tuple[dict, dict]], rows: list[dict], texts: dict[int, str] | None = None
) -> tuple[set[int], int]:
    """Which archived turns must not be added, because of old hidden rows.

    A hidden row without an archive id belongs to one of its candidates: the
    turns with its stored text (and its project, when it records one) that have
    no row with their archive id. A visible row without an id takes one
    candidate too. With more candidates than such rows it cannot be told which
    turn was hidden. When an old row of a text records no project, all turns of
    that text are solved together (as :meth:`VectorMemory._rows_that_stay`
    keeps them), but a row that records one still covers only a turn of it.

    ``turns`` are the agent's archived turns as ``(data, index row)`` and
    ``rows`` its vector rows (``VectorMemory.rows_of``). ``texts`` keeps the
    stored words per archive id from one call to the next: working them out for
    many turns takes seconds.

    Returns ``(blocked, unclear)``: the archive ids that must not be added, and
    how many of them no old row can stand for.
    """
    # VectorMemory._settle makes the same row-vs-turn count; change one, look at the other.
    from collections import Counter  # noqa: PLC0415

    texts = {} if texts is None else texts
    blocked: set[int] = set()
    unclear = 0
    old = [r for r in rows if r["span"] is None]
    hidden = {(r["text"], r["project"]) for r in old if r["hidden"]}
    if not hidden:
        return blocked, unclear
    hidden_texts = {text for text, _ in hidden}
    together = {r["text"] for r in old if r["project"] is None} & hidden_texts
    known = {r["span"] for r in rows}
    left: Counter = Counter()  # blocked turns per text and project
    for data, row in turns:
        if row["id"] in known:
            continue
        text = texts.get(row["id"])
        if text is None:
            text = texts[row["id"]] = _stored_text(data)
        key = (text, row.get("project") or None)
        if text in together or key in hidden:
            blocked.add(row["id"])
            left[key] += 1
    have = Counter((r["text"], r["project"]) for r in old)
    spare: Counter = Counter()  # turns per text that only a row without project fits
    for (text, project), n in left.items():
        over = n if project is None else max(0, n - have[text, project])
        if text in together:
            spare[text] += over
        else:
            unclear += over
    unclear += sum(max(0, n - have[text, None]) for text, n in spare.items())
    return blocked, unclear


def _reindex_check_turns(archive_turns, vector_rows, blocked, unclear_turns):
    """Determine per-turn presence for ``reindex --check``.

    Implements steps (c)-(f) from the reindex dry-run spec:
      (c) A turn is present when a row has its archive id (span).
      (d) Leave out the turns in ``blocked``.
      (e) Match the others one-to-one with visible rows without an archive id:
          first all turns with a row of the same stored text and the same project,
          then what is left with rows of that text that record no project.
          Each row stands for one turn.
      (f) ``missing`` is the number of turns left.
          ``reindexed_ok`` is ``missing == 0 and not unclear``.

    Returns ``(missing, reindexed_ok)``.
    """
    from collections import Counter  # noqa: PLC0415

    # Build lookup structures from vector rows.
    # - present_by_span: archive span ids that have a vector row (and are not blocked)
    # - by_text_project: (text, project) -> count of visible rows without a span
    # - by_text_no_project: text -> count of visible rows without a span or project
    present_by_span = set()
    by_text_project: Counter = Counter()
    by_text_no_project: Counter = Counter()

    for row in vector_rows:
        span = row.get("span")
        text = row.get("text", "")
        project = row.get("project")

        if span is not None and span not in blocked:
            present_by_span.add(span)
        # Step (e) matches only with visible rows that have no archive id.
        # Hidden rows never offset another turn; rows_of reports the key
        # ``hidden`` (not ``valid_to``, which is always None here).
        if row["hidden"]:
            continue
        if span is not None:
            continue
        if project is not None:
            by_text_project[(text, project)] += 1
        else:
            by_text_no_project[text] += 1

    missing = 0
    for data, row in archive_turns:
        span = row.get("id")
        text = _stored_text(data)
        project = row.get("project")

        # (d) Skip blocked turns.
        if row["id"] in blocked:
            continue

        # (c) A turn is present when a row has its archive id (span).
        if span is not None and span in present_by_span:
            continue

        # (e) Try to match with a row of the same stored text and the same project.
        proj_key = (text, project)
        if by_text_project.get(proj_key, 0):
            by_text_project[proj_key] -= 1
            continue

        # (e) Fall back to a row of the same text that records no project.
        if by_text_no_project.get(text, 0):
            by_text_no_project[text] -= 1
            continue

        # Not matched -> missing.
        missing += 1

    # (f) reindexed_ok is missing == 0 and not unclear.
    reindexed_ok = missing == 0 and not unclear_turns
    return missing, reindexed_ok


async def reconcile(*, agent: str, data_dir=None, repair: bool = True) -> dict:
    """Detect archive turns missing from the vector store and optionally re-add them.

    The append-only archive is the source of truth (Option A). The vector store
    is a derived index. A crash between the archive write and the vector write in
    :func:`ingest` leaves a turn present in the archive but absent from vector
    recall. This function detects and, when ``repair=True``, corrects that gap.

    **How missing is computed**

    Build a ``Counter`` (multiset) of texts from both stores, then subtract the
    vector multiset from the archive multiset. A text that appears twice in the
    archive but only once in the vector store counts as 1 missing copy; a text
    present in the archive but entirely absent from the vector store counts as N
    missing copies where N is its archive count.

    **Supersede guard**

    The vector multiset includes intentionally superseded rows, so a turn whose
    vector copy was soft-hidden by a correction is counted as *present* and is
    not re-added. Corrected/stale content is therefore never resurrected by
    reconcile.

    A hidden row of an early version records no archive id. When more turns
    have its words than there are rows for them, none of those turns is added
    and the surplus is reported as ``unclear_hidden`` (see
    :func:`_hidden_turns`).

    A missing turn whose words were hidden after it was archived is added as a
    hidden row, with an audit entry, and counted in ``added_hidden``. Its words
    were hidden when another row of the agent with the same text was, or when
    the text looked for by ``supersede`` is part of them. A changed collection
    file counts for its own chunks only. Restore such a row by its id. While a
    reindex is unfinished such a turn is left for that reindex.

    **Others writing at the same time**

    Adding takes time, and another process may store, hide or restore memories
    meanwhile. Before each write the store is looked at again: a turn that has
    its row by now, or whose words have an old row that changed since, is left
    for the next run. ``unclear_hidden`` is counted again at the end.

    **Claims**

    A repair also makes the claims of every archived turn that was never looked
    at: its span id is in no claim and not in the coverage log. This does not
    depend on the vectors. A check reports the number as ``claims_unchecked``
    and writes and extracts nothing.

    **Chunking**

    ``add()`` stores each turn as one row (no splitting). The comparison is done
    at the full-turn level: the archive's ``data.content`` field is compared
    directly against the stored ``text`` column values. Archive rows whose content
    field is empty or whitespace-only are skipped (they were skipped at ingest
    time too, so they can never be in the vector store).

    Args:
        agent: Agent name whose archive + vector entries are reconciled.
        data_dir: Optional taosmd data dir. Defaults to ``$TAOSMD_DATA_DIR`` or
            ``~/.taosmd``.
        repair: When True (default), re-add missing entries to the vector store.
            When False, only report without modifying (dry-run / ``--check``).

    Returns:
        ``{
            "agent": str,
            "archive_turns": int,   # non-empty conversation turns in the archive
            "vector_entries": int,  # entries in the vector store (incl. superseded)
            "missing": int,         # archive turns absent from the vector store,
                                    # not counting unclear ones
            "readded": int,         # entries this run re-added (0 when
                                    # repair=False)
            "added_hidden": int,    # entries added as hidden rows, because
                                    # their words were hidden; not in "readded"
            "checked_ok": bool,     # True when missing and unclear_hidden are 0
            "unclear_hidden": int,  # turns left out because they cannot be told
                                    # from a memory hidden by an early version
            "other_length": int,    # the agent's vectors from another embedder;
                                    # None when vectors are off (see "vectors")
            "unfinished": bool,     # True when a reindex of it was cut short
            "claims_unchecked": int,  # turns a repair looks at for claims; None
                                      # when the claims store cannot be read
            "claims_restored": int,   # claims added (0 when repair=False)
            "claim_failures": int,  # only when above 0: turns whose claims
                                      # could not be written
            "vectors": str,         # vector state: "on", "off", or "unknown"
                                    # healthy states are "unknown" and "on"
        }``

        ``other_length`` rows are not found by vector search; :func:`reindex`
        repairs them, reconcile does not. ``unfinished`` stays True after a
        repair when a row without an archive id (hidden, or a visible one) has
        the text of a turn that has no row with its id: run :func:`reindex`
        again. ``missing`` may not count such a turn. The states `unknown` and
        `on` are healthy. When it is `off`, ``other_length`` in the reply is
        None, not 0, and the CLI prints that vectors are off and the vectors of
        another embedder could not be counted, exit 1.
    """
    import json as _json
    from collections import Counter

    if not agent:
        raise ValueError("agent name is required")

    stores = await _ensure_stores(data_dir)
    archive = stores["archive"]
    vmem = stores["vector"]

    from taosmd.archive import EVENT_CONVERSATION

    # --- Build archive multiset -----------------------------------------
    # Use a large limit; the archive index is an SQLite table so this is fast.
    rows = await archive.query(
        event_type=EVENT_CONVERSATION,
        agent_name=agent,
        limit=1_000_000,
    )
    archive_texts: list[tuple[str, dict, dict]] = []  # (text, data, row) for re-add
    archive_counter: Counter[str] = Counter()
    # query() returns newest-first; iterate oldest-first so the representative
    # row kept per text value below is genuinely the first-seen (original)
    # archive row, matching what the hot ingest path wrote first.
    for row in reversed(rows):
        try:
            data = _json.loads(row.get("data_json", "{}"))
        except (_json.JSONDecodeError, TypeError):
            data = {}
        text = str(data.get("content", "")).strip()
        if not text:
            continue
        archive_counter[text] += 1
        # Keep the first-seen archive row per text value for metadata
        # reconstruction; duplicates will use the same metadata shape.
        archive_texts.append((text, data, row))

    # --- Build vector multiset (including superseded) -------------------
    # One read for everything below, and after the archive: ``add`` checks under
    # the write lock that what was worked out from it still holds.
    # Whether a reindex is unfinished comes first: one that begins after this read
    # clears rows seen below, and must not be marked as done here.
    needed = vmem.reindex_needed(agent)
    attempt = needed.pop("attempt")
    old_rows = vmem.rows_of(agent, "TRUE")
    since = vmem.rows_from_now(agent, old_rows)
    vector_counter: Counter[str] = Counter(r["text"] for r in old_rows)
    have = {r["span"] for r in old_rows}

    # --- Compute missing (count-aware subtraction) ----------------------
    missing_counter: Counter[str] = archive_counter.copy()
    missing_counter.subtract(vector_counter)
    # Discard zero or negative counts (present or over-represented in vector)
    missing: dict[str, int] = {t: c for t, c in missing_counter.items() if c > 0}

    # Texts with an old hidden row are counted turn by turn, not by text.
    hidden_texts = {r["text"] for r in old_rows if r["span"] is None and r["hidden"]}
    turns_of_agent = [(data, row) for _, data, row in archive_texts]
    stored_texts: dict[int, str] = {}
    blocked, unclear = _hidden_turns(turns_of_agent, old_rows, stored_texts)
    extra: dict[tuple, list[tuple[str, dict, dict]]] = {}
    # It holds the turns whose words match a hidden old row but that are not blocked.
    if hidden_texts:
        from taosmd.secret_filter import redact_secrets  # noqa: PLC0415

        for text, data, row in archive_texts:
            stored = redact_secrets(text)[0]
            if stored in hidden_texts:
                missing.pop(text, None)
                if row["id"] not in have and row["id"] not in blocked:
                    key = (stored, row.get("project") or None)
                    extra.setdefault(key, []).append((text, data, row))
        visible = Counter(
            (r["text"], r["project"])
            for r in old_rows
            if r["span"] is None and not r["hidden"]
        )
        for key, turns in extra.items():
            del turns[:visible[key]]

    total_missing = sum(missing.values()) + sum(map(len, extra.values()))

    readded = 0
    hides = None

    # A reindex that was cut short left the hidden rows and took the visible
    # ones. A row without an archive id may then belong to another turn with the
    # same text, and only reindex can match them. Such a text is left alone and
    # the rebuild stays unfinished: guessing could show a hidden memory again.
    unsure: set[str] = set()
    if repair and needed["unfinished"]:
        unsure = {r["text"] for r in old_rows if r["span"] is None}
        unsure &= {text for text, _, row in archive_texts if row.get("id") not in have}

    if repair and total_missing:
        # Build a lookup of text → [(archive data, index row), ...] keeping
        # every archive row per text, oldest first (archive_texts was built
        # from reversed newest-first query results). Each repaired copy must
        # carry its own row's span and metadata: stamping N copies with one
        # representative row would collapse distinct provenance onto a
        # single span.
        #
        # Only turns whose archive id has no vector row: a repeated text may
        # have one for some of its turns. Of those the newest are the missing
        # ones, because a vector row without an archive id is an old one.
        text_to_rows: dict[str, list[tuple[dict, dict]]] = {}
        for text, data, row in archive_texts:
            if row.get("id") not in have:
                text_to_rows.setdefault(text, []).append((data, row))

        to_add = [
            (text, data, row)
            for text, count in missing.items()
            if text not in unsure
            for data, row in text_to_rows.get(text, [])[-count:]
        ]
        to_add += [
            turn
            for (stored, _), turns in extra.items()
            if stored not in unsure
            for turn in turns
        ]
        hides = vmem.hidden_words(agent, caller="reconcile")
        for text, data, row in to_add:
            meta: dict = {"agent": agent}
            # Propagate role and timestamp from the archive entry where available.
            if "role" in data:
                meta["role"] = data["role"]
            if "timestamp" in data:
                meta["timestamp"] = data["timestamp"]
            meta.update(_session_meta(data))
            if "timestamp" not in meta and isinstance(
                row.get("timestamp"), (int, float)
            ):
                meta["timestamp"] = row["timestamp"]
            # Carry the archive row's nested user metadata (source_id,
            # forget_after, ...). Without it a repaired batch row loses its
            # source_id, so existing_source_ids() no longer sees it and a
            # re-POST of the same batch duplicates every repaired item.
            if isinstance(data.get("metadata"), dict) and data["metadata"]:
                meta["metadata"] = data["metadata"]
            # Repair must carry the same provenance the hot ingest path
            # writes: the project scope (so the row stays visible to
            # project-scoped search) and the archive_span_id (so the claims
            # gate can look up the verification status of its backing span).
            if row.get("project"):
                meta["project"] = row["project"]
            span_id = row.get("id")
            if isinstance(span_id, int) and span_id >= 0:
                meta["archive_span_id"] = span_id
            # A turn without a time counts as unknown on purpose, so keep row.get.
            new_id = await _add_vector(vmem, text, meta, since, hides, row.get("timestamp"))
            if new_id != -1 and new_id not in hides.added:
                readded += 1

    if repair:
        # Also when no vector is missing: a call can stop just before it settles.
        await _settle_entries(stores, agent)

    added_hidden = len(hides.added) if hides else 0
    vector_total = sum(vector_counter.values())
    all_added = readded + added_hidden == total_missing and not unsure
    if repair and needed["unfinished"] and all_added:
        # Every archived turn has a vector again: the cut-short reindex is done.
        needed["unfinished"] = not vmem.finish_reindex(agent, _last_span(rows), attempt)
    if repair:
        def _count(rows: list[dict]) -> int:
            return _hidden_turns(turns_of_agent, rows, stored_texts)[1]

        # Once before the write lock: a row hidden meanwhile can need the stored
        # words of many turns, and nobody can write while those are worked out.
        _count(vmem.rows_of(agent, "TRUE"))
        # missing is the number from the start of the run, unclear_hidden the one from its end.
        unclear = vmem.recount_unclear_hidden(agent, _count)

    # other_length and unfinished are read again after the repair, just before
    # the reply is built. The early reindex_needed read above is kept: its
    # attempt is needed by finish_reindex, and moving that read brings back a
    # race fixed in PR #999.
    needed_again = vmem.reindex_needed(agent)
    other_length = needed_again["other_length"]
    unfinished = needed_again["unfinished"]
    if vmem.vector_state == "off":
        # Vectors are off: the vectors of another embedder could not be counted.
        other_length = None

    # Claims do not depend on the vectors: hidden and unclear turns get theirs
    # too. They come last: a first run can take long, and what was found missing
    # above must be repaired before others change the store.
    claims_step = _ClaimsStep(stores, agent, "reconcile")
    words = {
        row["id"]: text for text, _, row in archive_texts if isinstance(row.get("id"), int)
    }
    unchecked = await _unchecked_spans(stores.get("claims"), list(words), "reconcile")
    if repair and unchecked is not None:
        for span, text in words.items():
            if span in unchecked:
                await claims_step.add(span, text)
                await asyncio.sleep(0)  # a first run reads every old turn
        _clear_pending(vmem, agent, claims_step.done | (set(words) - unchecked), "reconcile")

    result = {
        "agent": agent,
        "archive_turns": sum(archive_counter.values()),
        "vector_entries": vector_total,
        "missing": total_missing,
        "readded": readded,
        "added_hidden": added_hidden,
        "checked_ok": total_missing == 0 and not unclear,
        "other_length": other_length,
        "unfinished": unfinished,
        "unclear_hidden": unclear,
        "claims_unchecked": None if unchecked is None else len(unchecked),
        "claims_restored": claims_step.restored,
        "vectors": vmem.vector_state,
    }
    if claims_step.failures:
        result["claim_failures"] = claims_step.failures
    return result


def _last_span(rows: list[dict]) -> int:
    return max((r["id"] for r in rows if isinstance(r.get("id"), int)), default=-1)


async def reindex(*, agent: str, data_dir=None, check: bool = False) -> dict:
    """Re-embed an agent's vector store from the zero-loss archive.

    Switching embedders (e.g. MiniLM -> arctic-embed-s) produces an incompatible
    vector space: a store embedded under the old model cannot be queried with the
    new model. The append-only archive is the source of truth, so the safe,
    re-runnable fix is to clear the agent's visible vector rows and re-add every
    archive turn, which re-embeds each one under the *currently configured*
    embedder.

    Hidden rows (superseded, archived shelves, retired collection chunks) stay
    hidden: they are re-embedded where they are and their turns are not added
    again. Rows with no archived turn behind them are not rebuilt.

    A turn that had no row before the clear is added as :func:`reconcile` does
    it: hidden, if its words were hidden after it was archived. Turns that had a
    visible row get a visible one again. When a version that did not note which
    turns had a row was cut short, every turn whose words were hidden comes back
    hidden, unless only a single row was hidden by its id.

    A hidden row of an early version records no archive id. When more turns
    have its words than there are rows for them, none of those turns is added,
    and visible rows with the words stay where they are, except one without a
    project when the hidden row has one and several are possible. The surplus
    is reported as ``unclear_hidden`` and the reindex counts as finished.

    If it is cut short, the store remembers that; run it again to finish. Stop
    other taosmd processes first: one that still runs the old embedder keeps
    archiving, but it cannot write vectors to the rebuilt store.

    This is per-agent so live agents can be cut over one at a time. The archive
    is never modified, so a reindex can always be re-run.

    Args:
        agent: Agent name whose vector store is rebuilt from its archive.
        data_dir: Optional taosmd data dir. Defaults to ``$TAOSMD_DATA_DIR`` or
            ``~/.taosmd``.
        check: When True, a dry-run: report counts without modifying anything
            (``cleared`` and ``readded`` are 0).

    Returns:
        ``{
            "agent": str,
            "archive_turns": int,   # non-empty conversation turns in the archive
            "vector_before": int,   # agent's vector entries before reindex (incl. superseded)
            "cleared": int,         # rows deleted (0 when check=True)
            "readded": int,         # rows re-embedded and re-added (0 when check=True)
            "added_hidden": int,    # turns without a row that were added as hidden
                                    # rows, because their words were hidden
            "kept_hidden": int,     # rows that were hidden and still are
            "failed": int,          # turns that could not be embedded
            "unclear_hidden": int,  # turns left out because they cannot be told
                                    # from a memory hidden by an early version
            "missing": int,         # number of archived turns with no matching
                                    # vector row after per-turn matching (check mode only)
            "reindexed_ok": bool,   # True when missing == 0 and not
                                    # unclear_hidden. In check mode also True when
                                    # every archived turn has a visible row or a hidden
                                    # one.
            "overtaken": True,      # only when another reindex of the agent began
                                    # meanwhile and is not finished: run it again
            "claim_failures": int,  # only when above 0: turns added whose
                                    # claims could not be written
        }``

    Raises:
        StoreModeMismatch: The rows cannot be rebuilt now, for example because
            the configured embedder did not load. Nothing was cleared.
    """
    import json as _json

    if not agent:
        raise ValueError("agent name is required")

    stores = await _ensure_stores(data_dir)
    archive = stores["archive"]
    vmem = stores["vector"]

    from taosmd.archive import EVENT_CONVERSATION

    async def _archive_turns() -> list[tuple[dict, dict]]:
        """The agent's archive turns (source of truth) as (data, row)."""
        rows = await archive.query(
            event_type=EVENT_CONVERSATION,
            agent_name=agent,
            limit=1_000_000,
        )
        turns = []
        for row in rows:
            try:
                data = _json.loads(row.get("data_json", "{}"))
            except (_json.JSONDecodeError, TypeError):
                data = {}
            # Keep the index row alongside the parsed data: the project scope
            # and archive span id live on the row, not in data_json, and both
            # must be carried onto the rebuilt vector row (mirrors reconcile()).
            if str(data.get("content", "")).strip():
                turns.append((data, row))
        return turns

    archive_turns = await _archive_turns()

    # --- Count the agent's current vector entries (incl. superseded) ----
    vector_before = 0
    async for _text, _meta in vmem.iter_entries(agent=agent, include_superseded=True):
        vector_before += 1

    if check:
        settling = _settling(archive_turns)
        blocked, unclear = _hidden_turns(
            archive_turns, vmem.rows_after_settling(agent, settling)
        )
        # (b) Read vector rows separately: rows_after_settling leaves out ordinary
        # visible rows, so every healthy turn would look missing.
        vector_rows = vmem.rows_of(agent, "TRUE")
        missing, reindexed_ok = _reindex_check_turns(
            archive_turns, vector_rows, blocked, unclear
        )
        return {
            "agent": agent,
            "archive_turns": len(archive_turns),
            "vector_before": vector_before,
            "cleared": 0,
            "readded": 0,
            "added_hidden": 0,
            "kept_hidden": len(vmem.rows_of(agent, "valid_to IS NOT NULL")),
            "failed": 0,
            "unclear_hidden": unclear,
            "missing": missing,
            "reindexed_ok": reindexed_ok,
        }

    if not vector_before and not archive_turns:
        vmem.set_unclear_hidden(agent, 0)
        return {
            "agent": agent,
            "archive_turns": 0,
            "vector_before": 0,
            "cleared": 0,
            "readded": 0,
            "added_hidden": 0,
            "kept_hidden": 0,
            "failed": 0,
            "unclear_hidden": 0,
            "reindexed_ok": True,
        }

    # --- Clear the agent's visible rows, then rebuild from the archive ---
    kept, cleared, attempt = await vmem.begin_reindex(agent, _settling(archive_turns))
    without_row = vmem.turns_without_row(agent)  # None: cannot be told
    hides = vmem.hidden_words(
        agent, caller="reindex", rebuild=True, known=without_row is not None
    )
    # A newer run may add a turn, and it may be hidden, before this one gets to it.
    since = vmem.rows_from_now(agent)
    # Read again now that the old rows are gone: a turn another process stored
    # in between lost its vector to the clear and must be in this list. One it
    # stores from here on is matched by its archive id, so it is not doubled.
    archive_turns = await _archive_turns()
    # Visible rows with the words of an old hidden row were not cleared, so the
    # turns they belong to are still known. Now look up the missing projects.
    cleared += vmem.settle_visible(agent, _settling(archive_turns))
    blocked, unclear = _hidden_turns(archive_turns, vmem.rows_of(agent, "TRUE"))
    vmem.set_unclear_hidden(agent, unclear)

    claims_step = _ClaimsStep(stores, agent, "reindex")
    spans = [row["id"] for _, row in archive_turns]
    unchecked = await _unchecked_spans(stores.get("claims"), spans, "reindex")
    if unchecked is None:  # try them all, so that a failure is counted
        unchecked = set(spans)

    async def _add_back(data: dict, row: dict) -> int:
        """Add one archived turn again: its new row id, or -1."""
        text = str(data.get("content", "")).strip()
        meta: dict = {"agent": agent}
        # Propagate role and timestamp from the archive entry where available,
        # mirroring the metadata reconstruction used by reconcile().
        if "role" in data:
            meta["role"] = data["role"]
        if "timestamp" in data:
            meta["timestamp"] = data["timestamp"]
        meta.update(_session_meta(data))
        # The vector row's own clock restarts at the rebuild; keep the time the
        # turn was archived so answer_context does not date it by the reindex.
        if "timestamp" not in meta and isinstance(row.get("timestamp"), (int, float)):
            meta["timestamp"] = row["timestamp"]
        # Carry the archive row's nested user metadata (source_id, forget_after,
        # ...). Without it a rebuilt row loses its source_id, so
        # existing_source_ids() no longer sees it and a re-POST of the same
        # batch duplicates every reindexed item (same reason #182 fixed reconcile).
        if isinstance(data.get("metadata"), dict) and data["metadata"]:
            meta["metadata"] = data["metadata"]
        # Rebuild must carry the same provenance the hot ingest path writes: the
        # project scope (so the row stays visible to project-scoped search and,
        # crucially, does NOT leak into a different project's search for the same
        # agent) and the archive_span_id (so the claims gate can look up the
        # verification status of its backing span).
        if row.get("project"):
            meta["project"] = row["project"]
        span_id = row.get("id")
        if isinstance(span_id, int) and span_id >= 0:
            meta["archive_span_id"] = span_id
        if span_id in unchecked:
            await claims_step.add(span_id, text)
        lost = without_row is None or span_id in without_row
        return await _add_vector(
            vmem, text, meta, since, hides if lost else None, row.get("timestamp")
        )

    readded = failed = 0
    for data, row in reversed(archive_turns):  # oldest first, as ingested
        if row.get("id") in blocked or row.get("id") in vmem.archived_rows(agent):
            continue
        try:
            new_id = await _add_back(data, row)
        except (TypeError, ValueError, LookupError, AttributeError, ArithmeticError) as exc:
            # The rows are cleared already: what is wrong with one turn must not
            # keep the others out of search.
            logger.warning(
                "taosmd reindex: the turn with archive id %s of agent %s could not be "
                "added (%s)", row.get("id"), agent, type(exc).__name__,
            )
            new_id = -1
        if new_id == -1:
            failed += 1
        elif new_id not in hides.added:
            readded += 1

    await _settle_entries(stores, agent)
    if failed:  # the rebuild stays unfinished, whoever began the last one
        last = vmem.reindex_needed(agent)
        overtaken = last["unfinished"] and last["attempt"] != attempt
    else:
        overtaken = not vmem.finish_reindex(
            agent, _last_span([row for _, row in archive_turns]), attempt
        )
    if overtaken:
        logger.warning(
            "taosmd reindex: another reindex of agent %s began meanwhile and is not "
            "finished. When it no longer runs, run reindex again.",
            agent,
        )
    _clear_pending(vmem, agent, claims_step.done, "reindex")

    result = {
        "agent": agent,
        "archive_turns": len(archive_turns),
        "vector_before": vector_before,
        "cleared": cleared,
        "readded": readded,
        "added_hidden": len(hides.added),
        "kept_hidden": sum(r["hidden"] for r in kept),
        "failed": failed,
        "unclear_hidden": unclear,
        "reindexed_ok": failed == 0 and not unclear and not overtaken,
    }
    if overtaken:
        result["overtaken"] = True
    if claims_step.failures:
        result["claim_failures"] = claims_step.failures
    return result


async def supersede_vectors(
    match: str,
    *,
    agent: str | None = None,
    force: bool = False,
    data_dir=None,
) -> int:
    """Soft-supersede one agent's vector chunk(s) whose text contains ``match``.

    The explicit, manual correction path (``taosmd supersede``). ``agent`` is
    required unless ``force`` is set; a needle under 12 characters, or one that
    matches more than 20 rows, is refused with
    :class:`~taosmd.vector_memory.SupersedeRefused` unless ``force`` is set.
    Zero-loss: matched rows are retained, only stamped ``valid_to`` so
    ``search()`` skips them, and each hide is audited (see
    :func:`list_hidden_vectors` and :func:`restore_vectors`). Returns the number
    of rows superseded.
    """
    stores = await _ensure_stores(data_dir)
    ids = await stores["vector"].supersede_matching(
        match, agent=agent, force=force, caller="api"
    )
    return len(ids)


async def list_hidden_vectors(*, agent: str | None = None, data_dir=None) -> list[dict]:
    """List soft-hidden vector rows with the audit reason, if one is known."""
    stores = await _ensure_stores(data_dir)
    return await stores["vector"].list_hidden(agent=agent)


async def restore_vectors(
    ids: list[int] | None = None,
    *,
    since: str | None = None,
    agent: str | None = None,
    data_dir=None,
) -> list[int]:
    """Restore hidden vector rows by id, or every row hidden since a date.

    Pass ``ids`` or ``since`` (an ISO date; optionally with ``agent``). Never
    deletes anything. Returns the ids restored.
    """
    stores = await _ensure_stores(data_dir)
    vmem = stores["vector"]
    if ids:
        return await vmem.restore(ids, caller="api")
    if since:
        return await vmem.restore_all(since=since, agent=agent, caller="api")
    raise ValueError("restore_vectors needs ids or since")


async def still_hidden_with(ids: list[int], *, data_dir=None) -> list[int]:
    """Hidden rows that were written hidden because one of the rows ``ids`` was."""
    stores = await _ensure_stores(data_dir)
    return stores["vector"].still_hidden_with(ids)


__all__ = [
    "ingest",
    "search",
    "close_stores",
    "list_projects",
    "list_shelves",
    "list_pending_decisions",
    "resolve_pending_decision",
    "supersede_vectors",
    "list_hidden_vectors",
    "restore_vectors",
    "reconcile",
]
