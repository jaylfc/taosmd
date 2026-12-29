"""Local HTTP/REST API for taOSmd memory (stdlib only, zero deps).

An activation surface so non-Python apps and remote-on-LAN agents can read
and write taOSmd memory without embedding the Python package, in the spirit of
``qmd serve``. It is a thin JSON shell over :mod:`taosmd.service`, the same
shared core the upcoming MCP server (#84) sits on, so behaviour matches the
Python API and CLI exactly.

Design choices (matching the project's local-first, offline, additive vision):

* **stdlib only**: :class:`http.server.ThreadingHTTPServer` +
  :class:`~http.server.BaseHTTPRequestHandler`, :mod:`json`, no new deps.
* **local-first**: binds ``127.0.0.1`` by default. Pass a different host
  (e.g. ``0.0.0.0``) only to expose it on the LAN. There is **no auth by
  default**: on localhost that is fine (any local process already has the
  Python API). When binding to a routable address, set a bearer token
  (``TAOSMD_TOKEN`` or ``taosmd config set-token``) so every data and A2A
  endpoint requires ``Authorization: Bearer``, and put the port behind your
  own network controls as defense in depth. Admin operations use a separate
  ``admin_token`` (``TAOSMD_ADMIN_TOKEN`` or ``taosmd config set-admin-token``)
  that gates the admin surface only; it falls back to the server token when
  unset, so gating admin never has to lock the data plane (#154).

Security note
-------------
When a registry verifier is configured, ``POST /a2a/send`` runs in one of
two modes controlled by the ``a2a_auth_enforce`` config key:

* **verify-and-warn** (default, ``a2a_auth_enforce=false``): the registry
  EdDSA-JWT and grant check are performed; on failure a ``WARNING`` is logged
  (including the sender handle and reason) but the message is still accepted.
  This lets a deployment observe auth violations before enabling hard enforcement.
* **enforce** (``a2a_auth_enforce=true``): failure returns ``401`` (missing
  token) or ``403`` (bad token / no grant) and the message is dropped.

In both modes the token's ``sub`` claim is matched against the ``from`` field
to prevent impersonation, and an active grant in the grants feed is required.

``POST /a2a/import`` writes history, so it is stricter than send: it requires
a verified registry token in every mode. A request with no Bearer token, or a
server with no registry verifier configured, gets ``401`` and nothing is
written. A presented token that fails verification, or whose ``sub`` differs
from any envelope's ``from``, gets ``403``.

Posts to a thread that has membership rows (``POST /a2a/send`` and
``POST /a2a/import``, per envelope thread) need an active member as the
verified token ``sub``: no verified token is ``401`` in every mode, a
non-member is ``403``. Threads without membership rows are unchanged.

Thread membership writes (``POST /a2a/threads`` and the member add/remove
routes) require a verified registry token in every mode. The acting principal
is the token ``sub``; a body ``agent`` is optional and must equal it. No token
or no verifier is ``401``; a bad token, an ``agent`` mismatch or a missing
grant is ``403``.

Data endpoints (ingest, search, tasks) additionally support *optional* token
binding: when a Bearer token is present and the registry verifier is
configured, the token is verified and any ``project_id`` claim in it overrides
the request-supplied ``project`` value so callers cannot spoof their project
scope.  When no token is presented those endpoints behave exactly as today,
preserving the no-lockout, token-optional design.
* **additive + opt-in**: the server only runs when you start it; the
  Python API, CLI, and standalone use are untouched.
* **per-agent scoping**: every endpoint takes an ``agent`` and forwards it
  to the service layer, honouring the same isolation as the Python API.

Concurrency model
-----------------
:class:`ThreadingHTTPServer` hands each request to its own thread, but the
underlying stores hold thread-affine SQLite connections (created and cached
on first use). So rather than ``asyncio.run`` per request, which would bind
those connections to a request thread that later disappears, every async
service call is dispatched onto a single, long-lived background event-loop
thread (see :class:`_ServiceLoop`). All DB work therefore happens in one
context, sequentially, exactly like the single-threaded Python API. The
result is marshalled back to the calling request thread.

Endpoints
---------
``GET  /``                 -> the read-only inspection UI (``text/html``)
``GET  /ui``               -> alias of ``GET /``
``GET  /health``           -> ``{"status": "ok", "version": <str>, "commit": <str|null>,
                           "commit_source": <str|null>, "capabilities": [<str>]}``
                           ``status`` and ``version`` are the long-standing contract
                           (taOS and the dashboard consume both); ``commit`` and
                           ``commit_source`` mirror ``GET /version``; ``capabilities`` is
                           additive, the same list ``GET /version`` returns. ``sealing`` is
                           the secret-sealing state enum (``ready``, ``spooled``,
                           ``unavailable``, ``unknown``) and nothing else.
``GET  /version``          -> ``{"version", "commit", "commit_source", "built_at",
                           "built_at_source", "capabilities"}``
                           Public (like ``/health``), cheap, cacheable. ``capabilities``
                           is a list of stable contract identifiers (``collections.v1``,
                           ``grants.v1``, ``temporal.v1``, ``a2a.v1``, ``tasks.v1``, ...),
                           derived by probing the running build so it cannot claim a
                           feature the build lacks. A breaking change to a contract
                           becomes ``<name>.v2``, never a silent redefinition of ``.v1``.
                           Use it instead of status-code probing: unknown paths under an API
                           root return a JSON 404, unknown non-API paths still serve the
                           dashboard SPA, so a 200 proves nothing.
                           ``commit``/``built_at`` are best-effort and may be ``null``.
                           See :mod:`taosmd.capabilities`.
``POST /ingest``           ``{"text", "agent", "project"?, "timestamp"?, "role"?, "source_id"?}`` -> ingest result
                           (a turn dict; optional ``role``, ``session_id``,
                           ``turn_index``, ``session_date`` and ``source_id``
                           fields are forwarded verbatim; ``timestamp`` is
                           type-checked (int, float, str, or omitted; bool is
                           excluded) and coerced to epoch seconds, and anything
                           that cannot be coerced is a 400; ``role`` is passed
                           through to the library's turn sanitising. ``source_id``
                           retried turn idempotent on (shelf, source_id),
                           same contract as ``/ingest/batch``: the retry reports
                           ``duplicate`` and archives nothing new. An archived turn
                           that never got a vector gets its claims and vector from
                           the archive (not while vectors are off). A superseded
                           turn is not resurrected -- supersede hides a turn but
                           never deletes it.
                           When one or more vector writes fail (embedder down), the result
                           adds ``"vector_failures": int`` and ``"degraded": true``: the
                           turns are archived but not searchable until reconcile repairs
                           the gap. ``"claim_failures": int`` is added when the claims
                           of one or more turns could not be written.
``POST /ingest/batch``     ``{"items": [{"text", "id"?, "metadata"?: {"forget_after"?: float, "forget_reason"?: str, ...}}], "agent", "project"?}`` -> ``{"ingested", "skipped", ...}``
                           Per-item ``metadata`` may include ``forget_after`` (unix float) and
                           ``forget_reason`` (str) with the same TTL semantics as single ingest.
                           Adds ``"vector_failures": int`` and ``"degraded": true`` to the
                           result when embedding failed for one or more items (archived,
                           repairable via reconcile), same as single ingest, and
                           ``"claim_failures": int`` when claims could not be written.
``POST /refs/fetch``        ``{"ref": {"uri": "taos://<slug>/files/<path>", "sha256": "<hex>"}, "agent"}`` -> ``{"bytes": "<base64>", "sha256": "<hex>", "size": <int>}``
``POST /search``           ``{"query", "agent", "limit"?, "project"?, "also_include"?, "mode"?, "collection"?, "collections"?: [...], "collections_only"?: bool}`` -> ``{"hits": [...]}``
                           ``collection``/``collections`` add granted collections' indexed
                           content to the search (grants enforced per requesting agent;
                           collection hits carry ``collection_id``/``file_path``/``source``
                           metadata); ``collections_only`` restricts to them.
``POST /answer-context``   ``{"query", "agent", "budget_tokens", "limit"?, "project"?, "also_include"?, "mode"?, "collection"?, "collections"?: [...], "collections_only"?, "now"?, "neighbors"?, "include_facts"?}``
                           -> ``{"context", "guidance", "sessions_included", "sessions_trimmed",
                           "sessions_dropped", "hits_total", "tokens_used", "budget_available", "expanded"}``.
                           The context an agent answers from: ``Current date:`` line, then dated
                           session blocks oldest first, each turn kept whole and in order, inside
                           ``budget_tokens`` (a session that does not fit is trimmed to the hits that fit, never cut mid-turn).
                            Same auth, token binding, scoping and grants as ``/search``.
                            ``/ingest`` also takes optional ``timestamp`` (epoch
                            seconds or an offset-aware ISO-8601 string) and
                            ``role``, plus ``session_id``, ``turn_index`` and
                            ``session_date`` so a turn can be placed in its
                            session.
``GET  /search?q=&agent=&limit=&project=&also_include=a,b&mode=bm25&collection=&collections=a,b&collections_only=true``  -> ``{"hits": [...]}``
``GET  /projects``                                         -> ``{"projects": [...]}``
``GET  /shelves?project=``                                 -> ``{"shelves": [...]}``
``GET  /pending?agent=``                                   -> ``{"pending": [...]}``
``POST /pending/resolve``  ``{"id", "decision", "note"?}`` -> resolve result
``POST /a2a/send``         ``{"from", "body", "thread"?, "reply_to"?, "kind"?, "intent"?, "refs"?, "blocks"?}`` -> send receipt
                            ``refs``: optional list (<=8) of ``{"kind": doc|report|spec|log, "title", "uri", "sha256"?, "doc_id"?, "version"?, "for"?, "summary"?}``
                            ``blocks``: optional list of arbitrary objects (no schema validation); when present, ``body`` must be non-empty
                            ``kind``: optional chat|alarm|ack|digest|receipt|review|system (default chat); ``intent``: optional request|inform|done (default request), stating whether the message asks for an answer, only informs, or reports finished work
``GET  /a2a/messages``     ``?thread=&since=&limit=&fields=&format=``  -> ``{"messages": [...]}`` (``fields=id,sender,body`` projects keys; ``format=ndjson`` emits one message per line; ``since`` is an epoch timestamp in seconds, not a message id; values below 1e9 return 400)
``GET  /a2a/search``       ``?q=&limit=&thread=&sender=&since=``      -> ``{"messages": [...], "notice"}`` word search over the messages the caller may read, best match first; each message has the feed shape plus ``source``, ``confidence``, ``score_kind``; ``limit`` is 1 to 50, default 5
``GET  /a2a/mentions``    ``?since=&limit=&reader=``                  -> ``{"messages": [...]}`` (requires registry auth; ``reader`` is derived from the verified token ``sub``, or supplied as a query parameter when no verifier is configured)
``GET  /a2a/inbox``       ``?consumer=&limit=&include_kinds=&exclude_acked_by=&exclude_intents=``         -> ``{"messages": [...]}`` (``consumer`` is derived from the verified token ``sub`` when registry auth is configured; otherwise required as a query parameter; ``exclude_acked_by`` omits messages whose ``acked_by`` list contains the named principal; ``exclude_intents`` omits messages whose ``intent`` is one of the comma-separated values)
``POST /a2a/inbox/advance`` ``{"to_id": int}``                           -> ``{"ok": true}`` (principal derived from the verified token ``sub``)
``POST /a2a/ack``          ``{"message_id": int}``                      -> ``{"id", "acked_by", "ok"}`` (``by`` derived from the verified token ``sub``)
``POST /a2a/link/claim``   ``{"placement": str, "takeover"?, "start_after"?, "allow_many"?}`` -> ``{"generation", "unfinished", "heartbeat_s", "confirm_s"}`` (the agent is the verified token ``sub``; a channel the agent may not read is not counted; refusals: 409 ``not_in_list``/``other_placement``/``placement_replaced``, 400 ``bad_placement``/``too_many`` with ``count``, 409 ``old_generation`` elsewhere)
``POST /a2a/link/heartbeat`` ``{"generation": int, "busy"?}``           -> ``{"ok": true}`` (the agent is the verified token ``sub``; 409 ``old_generation`` when the generation is not the link's)
``POST /a2a/inbox/{id}/state`` ``{"generation": int, "attempt": int, "state": str, "error"?}`` -> ``{"state": "<name>"}`` (``state`` is one of ``queued``, ``in_session``, ``handled``, ``attempt_failed``; the agent is the verified token ``sub``; 404 ``no_row`` when the id is not 1 to 18 ASCII digits or the agent has no row, 400 ``bad_state``, 409 ``old_attempt``/``old_generation``)
``GET  /a2a/inbox/unhandled`` ``?consumer=&limit=``                     -> ``{"messages": [...]}`` (composed query: mentions past cursor minus acks; never lists inform or done mail, which needs no answer)
``GET  /a2a/inbox/stream`` ``?generation=<int>``                       -> SSE stream (text/event-stream) of ONE agent's own mail, oldest first: each frame has the message id on its ``id:`` line and the envelope plus ``attempt``, ``possible_repeat``, ``generation`` on its ``data:`` line. The agent is the verified token ``sub``; 401 without an identity, 400 for a parameter that is not ``generation``, a missing or bad one, or a forwarding server; 403 for a missing ``a2a_receive`` grant in enforce mode; 409 ``old_generation`` when the generation is not the link's. ``HEAD`` returns the headers only. One stream per agent: a new claim ends the old one. ``Last-Event-ID`` is ignored; the rows are the position.
``GET  /a2a/stream``       ``?thread=&since=&after_id=``   -> SSE stream (text/event-stream), sent as messages are written; each frame has the message id on its ``id:`` line; resume with ``after_id=`` or the ``Last-Event-ID`` header; ``since`` is an epoch timestamp in seconds, not a message id; values below 1e9 return 400
``GET  /a2a/threads``      ``?principal=``                  -> ``{"threads": [...]}`` thread list for the principal, ordered by latest activity desc; each entry has ``thread``, ``kind``, ``participants``, ``last_message: {id, ts, from, body_preview}`` (see notes below)
``GET  /a2a/threads/{thread}/messages`` ``?before=&after=&limit=`` -> ``{"thread", "messages": [...]}`` cursor-paginated message envelope, oldest-first
``POST /a2a/threads``                 ``{"thread", "participants", "agent"?}`` -> ``{"thread", "created", "active_members"}`` create a thread with initial participants (the verified token sub becomes owner; a verified token is required, 401 without one)
``GET  /a2a/threads/{thread}/members``           -> ``{"members": [...]}`` active members of a thread (owners + members); empty for open/legacy threads
``POST /a2a/threads/{thread}/members`` ``{"principal_id", "agent"?}`` -> ``{"thread", "principal_id", "added"}`` add a member (token sub must be an owner; verified token required)
``DELETE /a2a/threads/{thread}/members/{principal}`` ``{"agent"?}`` -> ``{"thread", "principal_id", "removed"}`` remove a member (token sub must be an owner; verified token required; last owner cannot be removed)
``GET  /a2a/channels``                                     -> ``{"channels": [...]}``
``GET  /a2a/members``      ``?channel=<name>``             -> ``{"members": [...]}``
``POST /tasks``            ``{"title", "body"?, "project"?, "assignee"?, "priority"?, "depends_on"?: [...], "created_by"}`` -> task object
``GET  /tasks``            ``?status=&project=&assignee=&limit=``  -> ``{"tasks": [...]}``
``GET  /tasks/ready``      ``?project=&assignee=&limit=``  -> ``{"tasks": [...]}``
``GET  /tasks/prime``      ``?project=&assignee=``         -> ``{"text": ..., "tasks": [...]}``
``GET  /tasks/edges``      ``?from_id=&to_id=&type=&project=&limit=`` -> ``{"edges": [...]}``
``POST /tasks/{id}``       ``{"status"?, "assignee"?, "priority"?, "body"?}`` -> updated task object
``POST /tasks/{id}/edges`` ``{"to_id", "type", "created_by"}``     -> edge record
``POST /tasks/{id}/edges/remove`` ``{"to_id", "type"}``   -> edge record with removed_ts

A2A chat read API (unified-chat slice 4) ``--`` /a2a/threads, /a2a/threads/{thread}/messages
``GET  /a2a/threads``      ``?principal=<agent>`` (optional) -> ``{"threads": [...]}``. A principal sees threads it
                            participates in, plus all open/legacy threads. Membership is not yet managed
                            (separate card), so every thread is open and therefore visible to every
                            principal; the ``principal`` param is accepted for forward compatibility.
                             ``title`` is omitted (no title store exists); ``unread_count`` is
                             omitted because the receipts subsystem tracks per-agent delivery
                             and seen marks but does not compute a per-message unread count.
                             Receipts are keyed by ``(message_id, agent_id)`` in the
                             ``a2a_receipts`` table: ``delivered_at`` is set once on first
                             delivery (INSERT OR IGNORE), ``seen_at`` is nullable and only
                             moves from null to a value (guarded by ``WHERE seen_at IS NULL``).
                             A missing row, or a row with ``seen_at IS NULL``, means the
                             client has no record of delivery or seen status for that agent,
                             which is distinct from the agent definitively not having seen
                             the message. Endpoints: ``POST /a2a/receipts`` records delivery,
                             ``PATCH /a2a/receipts`` records seen,
                             ``GET /a2a/messages/{id}/receipts`` lists all receipts for a
                             message, ``GET /a2a/receipts?message_id=X&agent=Y`` reads a
                             single receipt, and ``POST /a2a/admin/prune-receipts`` prunes
                             old rows.
                             Delivered marks are also written automatically for identified
                             SSE subscribers.
``GET  /a2a/threads/{thread}/messages`` ``?before=&after=&limit=`` -- cursor pagination in BOTH directions.
                            ``before`` walks backwards (older), ``after`` walks forwards (newer); messages
                            are always returned oldest-first. ``limit`` defaults to 50, max 200 (clamped).
Cursor vs since param table (``before``/``after`` vs ``since``):
                            ``since`` is ONLY an epoch timestamp; a message id fed to it parses as ~1970 and
                            replays history, so values below 1e9 are rejected (400). ``before``/``after``
                            accept an explicit message id (integer) as the recommended, stable cursor, or an
                            epoch timestamp (float >= 1e9). A bare integer is always a message id; a float is
                            always a timestamp. This makes the id-vs-timestamp trap unambiguous for the new
                            cursor params. Pass the ``id`` of the first/last message in the current page.
                            ``GET /a2a/stream`` takes ``after_id``, a message id only.

Collections (data plane; create/index/delete are admin, see below)
``GET  /collections [?project=]``              -> ``{"collections": [...]}`` (project matches links of either type)
``GET  /collections/{id}``                     -> ``{"collection": {...}}`` with status/stats/links/grants
                                               stats: files_indexed/files_unchanged/files_deleted/
                                               files_emptied/files_total, chunks_ingested/skipped/
                                               superseded, errors. files_deleted is files gone from
                                               disk, files_emptied is files still there but now empty
                                               (disjoint; both always present, 0 when none).
``POST /collections/{id}/link``                ``{"type": "taos"|"git", "id"}`` -> ``{"collection": {...}}``
``POST /collections/{id}/unlink``              same body; metadata only, never touches content
``POST /collections/{id}/grants``              ``{"agent"}`` -> grant query access -> ``{"collection": {...}}``
``DELETE /collections/{id}/grants/{agent}``    -> revoke -> ``{"collection": {...}}``

Admin endpoints (all require a configured server token; 403 if none is set)
``POST /collections``                          ``{"name", "kind": docs|codebase|mixed, "source_path", "embedder"?}``
                                              -> ``{"collection": {...}, "created": true}``
                                              source_path must resolve inside a configured
                                              collections.allowed_roots directory (400 otherwise;
                                              empty roots = collections off)
``POST /collections/{id}/index``               -> 202 ``{"status": "indexing", "job": <id>}``
                                              async; poll GET /collections/{id} until status is
                                              "ready" or "error"; stats update on completion;
                                              409 while an index is already running
``DELETE /collections/{id}``                   -> archive (reversible; content hidden from query,
                                              nothing destroyed; destruction only via wipe)
``POST /shelves``                              ``{"shelf_id", "project_id"?, "display_name"?}`` -> ``{"shelf": {...}, "created": bool}``
``POST /shelves/{id}/archive``                 ``?expect_empty=true``  -> ``{"archived": true, "rows_hidden": int}``
``POST /shelves/{id}/unarchive``               -> ``{"archived": false, "rows_restored": int}``
``POST /a2a/admin/delete-channel``             ``{"channel": str}`` -> ``{"deleted": true, "channel": str}``
``POST /a2a/admin/rename-channel``             ``{"from": str, "to": str}`` -> ``{"renamed": true, "from": str, "to": str}``
``POST /a2a/admin/supersede-message``          ``{"id": int}`` -> ``{"superseded": true, "id": int}``

Inspection UI
-------------
``GET /`` (and ``GET /ui``) serves a single self-contained HTML page: one
inline ``<style>`` and one inline vanilla ``<script>``, no external requests
or CDNs, so it works fully offline. It is a **read-only** inspector: it lets
you search memory and view the pending-review queue for an agent and read the
server health/version, all by consuming the JSON endpoints above via ``fetch``.
It exposes no destructive actions (no ingest, no resolve). The JSON endpoints
remain the integration surface; the page is just a thin local viewer.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hmac
import json
import logging
import math
import mimetypes
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import __version__, a2a_delivery, a2a_link, api as _api, capabilities, config as _config, keywrap, service

# ---------------------------------------------------------------------------
# Static webui helpers
# ---------------------------------------------------------------------------


def _webui_dir() -> Path | None:
    """Return the path to the built webui, or None if absent.

    Resolved via a path relative to this file, reliable in both wheel and
    source installs.
    """
    candidate = Path(__file__).parent / "webui"
    if (candidate / "index.html").exists():
        return candidate
    return None


_WEBUI_DIR: Path | None = _webui_dir()

# Extend mimetypes with types the stdlib may be missing.
_EXTRA_MIME = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".json": "application/json",
    ".map": "application/json",
}

logger = logging.getLogger(__name__)
_UNRESOLVED = (
    object()
)  # per-request identity cache: "not resolved yet" (None is a real result)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7900

# A2A envelope field limits (taOSmd #211)
_A2A_REF_KINDS = frozenset({"doc", "report", "spec", "log"})
_A2A_INTENTS = frozenset({"request", "inform", "done"})
_A2A_MAX_REFS = 8
_A2A_MAX_MESSAGE_BYTES = 64 * 1024  # 64 KB total (body+refs+blocks)
_A2A_MAX_IMPORT_BATCH = 100
_A2A_IMPORT_TOKEN_REQUIRED = "a2a import requires a verified token"
_A2A_MEMBERSHIP_TOKEN_REQUIRED = "a2a thread membership requires a verified token"
_A2A_KINDS = frozenset(
    {"chat", "alarm", "ack", "digest", "receipt", "review", "system"}
)

# Cursor pagination limits for /a2a/threads/{thread}/messages.
_A2A_MSG_DEFAULT_LIMIT = 50
_A2A_MSG_MAX_LIMIT = 200

# Upper cap for GET /memories?limit=. Negative values are rejected (400), and
# limit=0 yields zero rows (SQLite LIMIT 0). See tsk-au6qkw.
_MEMORY_DEFAULT_LIMIT = 50
_MEMORY_MAX_LIMIT = 500

# evidence budget cap for /answer-context over HTTP (library calls are
# unbounded; see answer_context.MAX_BUDGET_TOKENS for the legacy library cap)
_ANSWER_CONTEXT_MAX_BUDGET = 1_000_000


def _qs_param_names(query: str) -> set[str]:
    names: set[str] = set()
    for pair in query.split("&"):
        if not pair:
            continue
        if "=" in pair:
            names.add(unquote(pair.split("=", 1)[0]))
        else:
            names.add(unquote(pair))
    return names


def _validate_a2a_params(
    qs: dict, allowed: frozenset[str], raw_query: str = ""
) -> None:
    """Reject query parameters not in *allowed* with HTTP 400.

    General rule established here and on the authenticated controller proxy
    (taOS #2390): an unknown query parameter is a 400, never a silent no-op.
    A caller who misspells a parameter (e.g. ``after=`` or ``since_id=`` on
    the feed endpoints, which only accept ``since``) must learn it immediately,
    not infer it from results that look plausible.  The error message names
    both the offending parameters and the accepted set so the caller can
    self-correct in one round-trip.

    ``parse_qs`` drops parameters with blank values before they reach this
    function.  To catch that case, the raw query string is passed via
    *raw_query* and its parameter names are validated against the same
    allowlist.
    """
    unknown = set(qs.keys()) - allowed
    if raw_query:
        unknown |= _qs_param_names(raw_query) - allowed
    if unknown:
        raise _BadRequest(
            f"unknown query parameters: {sorted(unknown)}; allowed: {sorted(allowed)}"
        )


# `since` on the A2A feed endpoints is an epoch timestamp in seconds, not a
# message id. No taOS memory predates 2001, so a `since` below this floor is,
# with near-certainty, a message id a client mistook for a timestamp (the
# id-vs-timestamp footgun, taOS-dev #1447). Reject it loudly: the alternative
# is a silent full-history replay that looks exactly like `since` being
# ignored -- a fails-open flood (taOS-dev #1447, also noted by website-dev).
_SINCE_MIN_EPOCH = 1_000_000_000

# Whole-number cursors (message ids) are capped at this many digits so int()
# cannot blow up into a giant id on Python versions without the
# int_max_str_digits limit (3.10) or when the limit has been disabled
# (sys.set_int_max_str_digits(0)). CPython's default limit is 4300 digits.
_CURSOR_MAX_DIGITS = 4300


# How long an open /a2a/stream waits before it looks for itself. Messages of
# this process wake it at once; this is for messages another process wrote.
_STREAM_CHECK_SECONDS = 5.0
# Write timeout for the inbox stream connection. A timed-out write ends the
# stream quietly, like a client that went away.
_STREAM_WRITE_TIMEOUT_SECONDS = 30.0

# How long an open /a2a/inbox/stream waits between re-checks of the caller's
# identity (tsk-tsktju). The stream re-resolves the token on its own request
# thread at this cadence; a token withdrawn or run out ends the stream at the
# next check, not before.
_LINK_TOKEN_CHECK_SECONDS = 15.0


def _parse_stream_id(name: str, raw: str, head: int) -> int:
    """Parse the message id a stream resumes after; ``name`` is for the error.

    Only ASCII digits: no sign, no decimal point, no timestamp. An id above
    ``head`` (the newest one here) is refused: it is from another store.
    """
    if re.fullmatch(r"[0-9]+", raw) and len(raw) <= _CURSOR_MAX_DIGITS:
        value = int(raw)
        if value <= head:
            return value
    raise _BadRequest(
        f"{name} must be the id of a message in this archive (0 for all of them)"
    )


def _parse_since(since_raw: str | None) -> float | None:
    """Validate and parse a ``since`` query value into a float epoch timestamp.

    Returns ``None`` when ``since`` is absent so the caller can apply its own
    default. Raises :class:`_BadRequest` (HTTP 400) either when the value is
    not a parseable number, or when the parsed value is below the plausible
    epoch floor -- i.e. almost certainly a message id passed where a timestamp
    was expected. This turns the id-vs-timestamp footgun from a silent
    full-history replay into a loud, explicit error.
    """
    if since_raw is None:
        return None
    try:
        since = float(since_raw)
    except (TypeError, ValueError) as exc:
        raise _BadRequest("'since' must be a float timestamp") from exc
    if not math.isfinite(since):
        raise _BadRequest("'since' must be a finite number")
    if since < _SINCE_MIN_EPOCH:
        raise _BadRequest(
            "'since' is an epoch timestamp in seconds; got "
            f"{since_raw} which looks like a message id - "
            "use the message's ts field, or omit since"
        )
    return since


def _parse_cursor(raw: str | None) -> int | float | None:
    """Parse a cursor value into an int (message id) or float (timestamp).

    The cursor text must be ASCII: non-ASCII text, including non-ASCII
    whitespace around a number, is rejected. The text is stripped of
    ASCII whitespace only. A value written as a whole number (ASCII
    digits, with an optional leading sign) is a message id and is returned
    as an int; an int with more than _CURSOR_MAX_DIGITS digits is rejected
    (HTTP 400) by taOSmd itself on every supported Python version, not just
    under CPython's int_max_str_digits limit. Any other number, including a whole
    number written with a decimal point or exponent, is a timestamp and
    must be a finite float of epoch seconds (at least 1e9); a float
    below that is rejected because it looks like a message id.

    Returns ``None`` when ``raw`` is absent. Raises :class:`_BadRequest`
    (HTTP 400) when the value contains non-ASCII characters, cannot be
    parsed, is a non-finite number, or is a float timestamp below the
    epoch floor.
    """
    if raw is None:
        return None
    if not raw.isascii():
        raise _BadRequest("cursor must be a number")
    text = raw.strip()
    if re.fullmatch(r"[+-]?[0-9]+", text):
        digits = text.lstrip("+-")
        if len(digits) > _CURSOR_MAX_DIGITS:
            raise _BadRequest("cursor must be a number")
        try:
            return int(text)
        except ValueError as exc:
            raise _BadRequest("cursor must be a number") from exc
    try:
        val = float(text)
    except (TypeError, ValueError) as exc:
        raise _BadRequest("cursor must be a number") from exc
    if not math.isfinite(val):
        raise _BadRequest("cursor must be a finite number")
    if val < _SINCE_MIN_EPOCH:
        raise _BadRequest(
            "cursor timestamp must be epoch seconds >= 1e9; got "
            f"{raw} which looks like a message id"
        )
    return val


# A single self-contained page: one inline <style> and one inline vanilla
# <script>, no external requests, so it works fully offline. Read-only: it
# only calls the GET /health, POST /search and GET /pending endpoints and
# renders the results. No ingest/resolve/destructive actions are exposed.
_INSPECTION_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>taOSmd inspector</title>
<style>
  :root {
    --bg: #0f1115; --panel: #181b22; --border: #2a2f3a; --text: #e6e8ec;
    --muted: #9aa3b2; --accent: #6ea8fe; --chip: #232834;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  header {
    padding: 16px 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap;
  }
  header h1 { font-size: 18px; margin: 0; font-weight: 600; }
  header .tag { color: var(--muted); font-size: 13px; }
  #health { margin-left: auto; color: var(--muted); font-size: 13px; }
  main { max-width: 860px; margin: 0 auto; padding: 20px; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; margin-bottom: 20px;
  }
  .card h2 { font-size: 15px; margin: 0 0 12px; font-weight: 600; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font: inherit; width: 100%;
  }
  input:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
  .field { flex: 1 1 160px; }
  .field.grow { flex: 3 1 320px; }
  button {
    background: var(--accent); color: #0b1020; border: 0; border-radius: 6px;
    padding: 8px 16px; font: inherit; font-weight: 600; cursor: pointer;
    align-self: flex-end;
  }
  button:hover { filter: brightness(1.08); }
  button:disabled { opacity: .5; cursor: default; }
  .results { margin-top: 14px; }
  .hit {
    border: 1px solid var(--border); border-radius: 8px; padding: 12px;
    margin-bottom: 10px; background: var(--bg);
  }
  .hit .text { white-space: pre-wrap; word-break: break-word; }
  .meta { margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; }
  .chip {
    background: var(--chip); color: var(--muted); font-size: 12px;
    padding: 2px 8px; border-radius: 999px;
  }
  .empty, .err { color: var(--muted); font-size: 14px; padding: 6px 0; }
  .err { color: #ff8c8c; }
  .note { color: var(--muted); font-size: 12px; margin-top: 6px; }
  /* A2A bus */
  .a2a-list {
    margin-top: 14px; max-height: 340px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 6px;
  }
  .a2a-msg {
    border-radius: 8px; padding: 8px 12px; max-width: 85%;
    background: var(--chip); word-break: break-word;
  }
  .a2a-msg.left  { align-self: flex-start; background: #1b2330; }
  .a2a-msg.right { align-self: flex-end;   background: #251c33; }
  .a2a-msg .sender { font-size: 12px; color: var(--accent); font-weight: 600; margin-bottom: 2px; }
  .a2a-msg.right .sender { color: #a78bfa; }
  .a2a-msg .body { white-space: pre-wrap; }
  .a2a-msg .ts { font-size: 11px; color: var(--muted); margin-top: 4px; text-align: right; }
  .a2a-status { color: var(--muted); font-size: 13px; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <h1>taOSmd inspector</h1>
  <span class="tag">read-only local memory viewer</span>
  <span id="health">checking…</span>
</header>
<main>
  <section class="card" aria-labelledby="search-h">
    <h2 id="search-h">Search memory</h2>
    <div class="row">
      <div class="field">
        <label for="agent">Agent</label>
        <input id="agent" placeholder="agent name" autocomplete="off" value="default">
      </div>
      <div class="field grow">
        <label for="query">Query</label>
        <input id="query" placeholder="what do you want to recall?" autocomplete="off">
      </div>
      <button id="searchBtn" type="button">Search</button>
    </div>
    <div class="results" id="searchResults"></div>
  </section>

  <section class="card" aria-labelledby="pending-h">
    <h2 id="pending-h">Pending review queue</h2>
    <div class="row">
      <button id="pendingBtn" type="button">Load pending decisions</button>
    </div>
    <p class="note">Read-only. Resolve decisions from the CLI (<code>taosmd review</code>).</p>
    <div class="results" id="pendingResults"></div>
  </section>

  <section class="card" aria-labelledby="a2a-h">
    <h2 id="a2a-h">A2A bus</h2>
    <div class="row">
      <div class="field">
        <label for="a2aThread">Thread</label>
        <input id="a2aThread" value="general" autocomplete="off">
      </div>
      <button id="a2aConnectBtn" type="button">Connect</button>
    </div>
    <p class="note">Read-only live view. Agents write via <code>POST /a2a/send</code>.</p>
    <div class="a2a-list" id="a2aList" aria-live="polite" aria-label="A2A messages"></div>
    <div class="a2a-status" id="a2aStatus"></div>
  </section>
</main>
<script>
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };

  function esc(v) {
    // Escapes for BOTH element and attribute contexts: quotes must be
    // encoded because values like the A2A sender name are interpolated
    // into attributes (data-sender="..."), and the bus is free-handle.
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function chip(label, value) {
    if (value === undefined || value === null || value === "") return "";
    return '<span class="chip">' + esc(label) + ": " + esc(value) + "</span>";
  }

  function loadHealth() {
    fetch("/health").then(function (r) { return r.json(); }).then(function (d) {
      $("health").textContent = "ok · v" + (d.version || "?");
    }).catch(function () {
      $("health").textContent = "unreachable";
    });
  }

  function search() {
    var agent = $("agent").value.trim();
    var query = $("query").value.trim();
    var out = $("searchResults");
    if (!agent || !query) {
      out.innerHTML = '<div class="err">Enter both an agent and a query.</div>';
      return;
    }
    out.innerHTML = '<div class="empty">Searching…</div>';
    fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agent: agent, query: query, limit: 10 })
    }).then(function (r) {
      return r.json().then(function (d) { return { ok: r.ok, body: d }; });
    }).then(function (res) {
      if (!res.ok) {
        out.innerHTML = '<div class="err">' + esc(res.body.error || "search failed") + "</div>";
        return;
      }
      var hits = res.body.hits || [];
      if (!hits.length) { out.innerHTML = '<div class="empty">No matches.</div>'; return; }
      out.innerHTML = hits.map(function (h) {
        return '<div class="hit"><div class="text">' + esc(h.text) + "</div>" +
          '<div class="meta">' +
          chip("source", h.source) +
          chip("confidence", typeof h.confidence === "number" ? h.confidence.toFixed(3) : h.confidence) +
          chip("when", h.timestamp) +
          "</div></div>";
      }).join("");
    }).catch(function (e) {
      out.innerHTML = '<div class="err">' + esc(e.message || e) + "</div>";
    });
  }

  function loadPending() {
    var agent = $("agent").value.trim();
    var out = $("pendingResults");
    out.innerHTML = '<div class="empty">Loading…</div>';
    var url = "/pending" + (agent ? "?agent=" + encodeURIComponent(agent) : "");
    fetch(url).then(function (r) {
      return r.json().then(function (d) { return { ok: r.ok, body: d }; });
    }).then(function (res) {
      if (!res.ok) {
        out.innerHTML = '<div class="err">' + esc(res.body.error || "request failed") + "</div>";
        return;
      }
      var rows = res.body.pending || [];
      if (!rows.length) { out.innerHTML = '<div class="empty">Nothing pending.</div>'; return; }
      out.innerHTML = rows.map(function (p) {
        var triple = [p.subject, p.predicate, p.object].filter(Boolean).join(" → ");
        return '<div class="hit"><div class="text">' + esc(triple || p.id) + "</div>" +
          '<div class="meta">' +
          chip("kind", p.kind) +
          chip("id", p.id) +
          "</div></div>";
      }).join("");
    }).catch(function (e) {
      out.innerHTML = '<div class="err">' + esc(e.message || e) + "</div>";
    });
  }

  // ----- A2A bus -----------------------------------------------------------
  var _a2aEs = null;

  function _a2aSenders() {
    // Collect unique senders from existing messages to decide left/right alignment.
    var items = $("a2aList").querySelectorAll(".a2a-msg");
    var seen = [];
    items.forEach(function (el) { var s = el.dataset.sender; if (s && seen.indexOf(s) === -1) seen.push(s); });
    return seen;
  }

  function _renderMsg(msg, senderIndex) {
    var side = (senderIndex % 2 === 0) ? "left" : "right";
    var ts = msg.ts ? new Date(msg.ts * 1000).toLocaleTimeString() : "";
    return '<div class="a2a-msg ' + side + '" data-sender="' + esc(msg.from || "") + '">' +
      '<div class="sender">' + esc(msg.from || "?") + '</div>' +
      '<div class="body">' + esc(msg.body || "") + '</div>' +
      '<div class="ts">' + esc(ts) + (msg.reply_to ? " · ↩ " + esc(String(msg.reply_to)) : "") + '</div>' +
      '</div>';
  }

  function _appendMsg(msg) {
    var list = $("a2aList");
    var senders = _a2aSenders();
    var idx = senders.indexOf(msg.from || "");
    if (idx === -1) { idx = senders.length; }
    list.insertAdjacentHTML("beforeend", _renderMsg(msg, idx));
    list.scrollTop = list.scrollHeight;
  }

  function a2aConnect() {
    var thread = $("a2aThread").value.trim() || "general";
    var list = $("a2aList");
    var status = $("a2aStatus");

    if (_a2aEs) { _a2aEs.close(); _a2aEs = null; }
    list.innerHTML = "";
    status.textContent = "Loading history…";

    fetch("/a2a/messages?thread=" + encodeURIComponent(thread) + "&limit=200")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        var msgs = d.messages || [];
        var senderMap = {};
        var senderCount = 0;
        msgs.forEach(function (msg) {
          var s = msg.from || "";
          if (!(s in senderMap)) { senderMap[s] = senderCount++; }
          list.insertAdjacentHTML("beforeend", _renderMsg(msg, senderMap[s]));
        });
        list.scrollTop = list.scrollHeight;
        status.textContent = "Connected · thread: " + thread;
        var es = new EventSource("/a2a/stream?thread=" + encodeURIComponent(thread));
        _a2aEs = es;
        es.onmessage = function (e) {
          try {
            var msg = JSON.parse(e.data);
            _appendMsg(msg);
          } catch (_) {}
        };
        es.onerror = function () {
          status.textContent = "Disconnected from stream. Reload to reconnect.";
        };
      })
      .catch(function (e) {
        status.textContent = "Failed to load history: " + esc(e.message || e);
      });
  }

  $("a2aConnectBtn").addEventListener("click", a2aConnect);
  $("a2aThread").addEventListener("keydown", function (e) { if (e.key === "Enter") a2aConnect(); });

  $("searchBtn").addEventListener("click", search);
  $("query").addEventListener("keydown", function (e) { if (e.key === "Enter") search(); });
  $("pendingBtn").addEventListener("click", loadPending);
  loadHealth();
})();
</script>
</body>
</html>
"""


class _BadRequest(Exception):
    """Raised for malformed input -> 400."""


class _ServiceLoop:
    """A single background thread running one asyncio event loop.

    All store/DB work runs here so the thread-affine SQLite connections are
    created and used in exactly one thread, no matter which request thread
    issued the call. ``run(coro)`` blocks the caller until the coroutine
    completes and returns its result (or re-raises its exception).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            name="taosmd-service-loop",
            daemon=True,
        )
        self._thread.start()

    def _submit(self, coro):
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("the service loop is closed")
                return asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            # Server teardown mid-poll. Close the coroutine so it is not left
            # un-awaited, then surface the failure.
            coro.close()
            raise

    def run(self, coro):
        try:
            return self._submit(coro).result()
        except concurrent.futures.CancelledError:
            raise RuntimeError("the service loop was closed during the call") from None

    def spawn(self, coro) -> None:
        """Fire-and-forget: schedule ``coro`` on the loop without blocking.

        Used for background jobs (collection indexing) that outlive the HTTP
        request. The coroutine must handle its own exceptions (the returned
        future is intentionally not awaited).
        """
        self._submit(coro)

    def close(self) -> None:
        """End every open call, then the thread.

        A call left open would keep the locks it holds for the rest of the
        process, and its caller would wait for ever.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            asyncio.run_coroutine_threadsafe(self._end(), self._loop)
        self._thread.join(timeout=5)
        self._loop.close()

    async def _end(self) -> None:
        tasks = asyncio.all_tasks() - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        if tasks:
            _, still_open = await asyncio.wait(tasks, timeout=3)
            if still_open:
                logger.warning("service loop: %d open calls did not end", len(still_open))
        # One round later, so that the callers get their results first.
        self._loop.call_soon(self._loop.stop)


# API roots: first path segment of every route the dispatcher handles.
# Unknown GET paths under these roots fall through to the JSON 404 below
# instead of the SPA index.html. Add new roots here when a new top-level
# route is added.
_API_ROOTS = frozenset({
    "a2a", "answer-context", "collections", "controls", "graph", "health",
    "ingest", "memories", "pending", "projects", "refs", "search", "shelves",
    "stats", "tasks", "version", "generator-profile",
})


def _make_handler(data_dir, runner: _ServiceLoop, verifier=None, grants_verifier=None,
                  inbox_streams=None, inbox_streams_lock=None):
    """Build a handler class bound to a fixed ``data_dir``.

    ThreadingHTTPServer instantiates the handler per request, so the data dir
    is closed over here rather than threaded through every call site.
    ``inbox_streams`` and ``inbox_streams_lock`` are the per-server
    one-stream-per-agent state (tsk-tsktju), shared by every handler instance;
    :func:`make_server` always passes them. When omitted (a test builds the
    handler directly) they default to a private dict and lock, so the inbox
    stream still works.

    If the server has ``server_token`` set in its own config (or the
    ``TAOSMD_TOKEN`` env var), every data/A2A JSON endpoint requires a
    matching ``Authorization: Bearer <token>`` header and returns ``401``
    otherwise. ``GET /health``, ``GET /version``, ``GET /``, ``GET /ui``, and
    static assets are always open so monitoring probes, capability/drift probes,
    and the inspection UI keep working.
    """
    if inbox_streams is None:
        inbox_streams = {}
    if inbox_streams_lock is None:
        inbox_streams_lock = threading.Lock()
    # Read the server-side expected token once at handler-class creation time.
    # This is the token the *server* checks (not the client's outbound token).
    _server_token: str | None = _config.get_server_token(data_dir)

    # Dedicated admin token (#154). When set it gates the admin surface ONLY,
    # independently of the data-plane server token, so an operator can authorize
    # admin ops without locking data/A2A endpoints behind a server token. When
    # unset, the admin surface falls back to the server token (back-compat).
    _admin_token: str | None = _config.get_admin_token(data_dir)

    # Whether to serve the web dashboard (/ /ui static assets SPA fallback).
    # Defaults True for standalone installs; False when managed_by=taos (taOS
    # apps render everything). Overridable via config/env.
    _serve_dashboard: bool = _config.get_serve_dashboard(data_dir)

    # Opt-in A2A registry verifier. Injected for tests; otherwise built from the
    # configured registry URL. When None, the bus trusts the handle (standalone).
    _registry_verifier = verifier
    _grants_verifier = grants_verifier
    if _registry_verifier is None:
        _registry_url = _config.get_registry_url(data_dir)
        if _registry_url:
            from . import registry_auth  # noqa: PLC0415 - optional path

            registry_auth._require_jwt()
            # The revoked and grants feeds are admin-gated (#710/#719): send the
            # configured taOS local token on them; pin the issuer.
            _registry_admin_token = _config.get_registry_token(data_dir)
            _human_principal_ids = set(_config.get_human_principal_ids(data_dir))
            _staleness_bound = _config.get_registry_staleness_bound(data_dir)
            _registry_verifier = registry_auth.verifier_from_url(
                _registry_url,
                revoked_token=_registry_admin_token,
                expected_iss=registry_auth.REGISTRY_ISS,
                human_principal_ids=_human_principal_ids,
                staleness_bound=_staleness_bound,
                bus_id=_config.get_bus_id(data_dir),
            )
            _grants_verifier = registry_auth.grants_verifier_from_url(
                _registry_url,
                grants_token=_registry_admin_token,
            )

    _names_refusals = a2a_delivery.RefusalLog(logger)

    # Paths that are always public regardless of the token setting.
    _PUBLIC_PATHS = frozenset({"/", "/ui", "/health", "/version"})

    class TaosmdHandler(BaseHTTPRequestHandler):
        server_version = f"taosmd/{__version__}"

        # ----- plumbing ----------------------------------------------------
        def log_message(self, fmt, *args):  # noqa: A002 - stdlib signature
            if not getattr(self, "_no_access_log", False):
                logger.info("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_html(self, status: int, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _serve_spa(self) -> None:
            """Serve the built React SPA index.html, or fall back to the inline UI."""
            if _WEBUI_DIR is not None:
                self._send_file(_WEBUI_DIR / "index.html", "text/html; charset=utf-8")
            else:
                self._send_html(200, _INSPECTION_UI_HTML)

        def _try_serve_static(self, path: str) -> bool:
            """Try to serve a static asset from webui/.

            Returns True if the asset was served, False if not found.
            """
            if _WEBUI_DIR is None:
                return False
            # Strip leading slash and prevent path traversal
            rel = path.lstrip("/")
            target = (_WEBUI_DIR / rel).resolve()
            try:
                target.relative_to(_WEBUI_DIR.resolve())
            except ValueError:
                return False
            if not target.is_file():
                return False
            suffix = target.suffix.lower()
            ctype = (
                _EXTRA_MIME.get(suffix)
                or mimetypes.guess_type(str(target))[0]
                or "application/octet-stream"
            )
            self._send_file(target, ctype)
            return True

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise _BadRequest(f"invalid JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise _BadRequest("JSON body must be an object")
            return parsed

        # ----- auth helpers ------------------------------------------------
        def _check_token(self, path: str) -> bool:
            """Return True when the request is authorised to proceed.

            If ``_server_token`` is not set, every request is authorised.
            Public paths (health, UI) are always authorised.
            Otherwise the ``Authorization: Bearer <token>`` header must match.
            """
            if not _server_token:
                return True
            if path.rstrip("/") in _PUBLIC_PATHS or not path.rstrip("/"):
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                return auth[len("Bearer ") :].strip() == _server_token
            return False

        def _get_authenticated_agent_id(self) -> str | None:
            """Return the agent identity from a verified registry token, or None.

            The token is verified via ``_registry_verifier.authorize``; the
            claimed identity is the token's own ``sub`` claim, so the
            ``sub == claimed_from`` policy is satisfied by construction and
            only the signature/revocation/issuer checks actually filter.  A
            forged token (bad signature) raises ``AuthError`` and yields
            ``None``; a valid token yields its ``sub``.  When no registry
            verifier is configured (standalone) it yields ``None``: receipt
            writes require an authenticated identity, never a body claim.

            The verified caller is cached on the handler instance per request
            so that ``_acl_allows`` and other ACL checks do not re-resolve
            identity on every row.
            """
            cached = getattr(self, "_cached_agent_id", _UNRESOLVED)
            if cached is not _UNRESOLVED:
                return cached
            self._cached_agent_id = self._resolve_authenticated_agent_id()
            return self._cached_agent_id

        def _resolve_authenticated_agent_id(self) -> str | None:
            if _registry_verifier is None:
                return None
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                return None
            token = auth[len("Bearer ") :].strip()
            if not token:
                return None
            from . import registry_auth as _ra  # noqa: PLC0415

            try:
                import jwt as _jwt  # noqa: PLC0415

                unverified = _jwt.decode(token, options={"verify_signature": False})
                claimed = unverified.get("sub", "") or ""
                claims = _registry_verifier.authorize(token, claimed)
                sub = claims.get("sub", "") or ""
                # Cache the verified claims so the a2a_receive grant check
                # (tsk-tsktju) can tell a human assertion from an agent.
                self._cached_claims = claims if sub else None
                return sub if sub else None
            except _ra.AuthError:
                self._cached_claims = None
                return None
            except Exception:  # noqa: BLE001
                self._cached_claims = None
                return None

        @staticmethod
        def _is_a2a_read_path(path: str) -> bool:
            """True for a GET path the A2A read gate covers.

            Everything under ``/a2a`` except ``/a2a/admin/...`` (which has its
            own gate). The check runs on the raw path and on its URL-decoded
            form, so an encoded variant is gated even when the router would
            not match it; only a raw ``/a2a/admin/`` prefix is exempt.

            ``/a2a/inbox/stream`` is exempt too (tsk-tsktju): it is the read
            side of an agent's link, like the POST link routes (claim,
            heartbeat, state), which the read gate never covered. Its own
            handler answers 401 without an identity in every auth mode, which
            the generic gate's 403 for a bad token would pre-empt.
            """

            def _under(p: str) -> bool:
                return p == "/a2a" or p.startswith("/a2a/")

            if path == "/a2a/admin" or path.startswith("/a2a/admin/"):
                return False
            if path.rstrip("/") == "/a2a/inbox/stream":
                return False
            return _under(path) or _under(unquote(path))

        def _a2a_receive_grant(
            self, sub: str, claims: dict | None
        ) -> tuple[bool, int | None, str, str, bool]:
            """The ``a2a_receive`` grant check, shared by the read gate and
            the inbox stream (tsk-tsktju repair). One helper, no copy.

            Returns ``(ok, status, msg, detail, fail_closed)``:

            - no grants verifier configured: pass;
            - a human assertion: pass (a human has no registry grant);
            - no active ``a2a_receive`` grant: ``403`` with
              ``a2a read: no a2a_receive grant``; the caller refuses in
              enforce mode and logs and goes on in warn mode;
            - the grant cannot be checked (``AuthError``): ``403``
              ``a2a read: grants unavailable`` in BOTH modes (fail closed),
              with ``fail_closed`` True.
            """
            from . import registry_auth  # noqa: PLC0415

            if _grants_verifier is None or registry_auth.claims_are_human(claims or {}):
                return True, None, "", "", False
            try:
                if not _grants_verifier.has_grant(sub, scope="a2a_receive"):
                    return (
                        False,
                        403,
                        "a2a read: no a2a_receive grant",
                        f"no active a2a_receive grant for {sub!r}",
                        False,
                    )
            except registry_auth.AuthError as exc:
                return False, 403, "a2a read: grants unavailable", str(exc), True
            return True, None, "", "", False

        def _require_a2a_reader(self, path: str) -> bool:
            """Gate for every ``GET /a2a/...`` read route (enforce-mode READ auth).

            Applies only when a registry verifier is configured. Returns True
            when the request may go on; on False the refusal has been written.

            * no Bearer token: 401;
            * a token that fails verification (signature, issuer, revoked): 403,
              except a failed human assertion (expired, wrong aud ...): 401;
            * a verified agent with no active ``a2a_receive`` grant (when a
              grants verifier is configured): 403;
            * a verified human assertion is accepted without a grant.

            In warn mode (``a2a_auth_enforce`` off) a missing token or a missing
            grant is logged as a WARNING and the read goes on; a presented
            credential that fails verification, or a grant that cannot be
            checked, is still refused. A Bearer equal to the configured
            ``server_token`` is not a registry token and counts as missing.
            Error bodies are fixed text; the detail goes to the log. The
            verified identity is cached for the membership read gate and the
            per-handler identity checks.
            """
            if _registry_verifier is None or not self._is_a2a_read_path(path):
                return True
            from . import registry_auth  # noqa: PLC0415

            auth = self.headers.get("Authorization", "")
            token = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
            if (
                token
                and _server_token
                and hmac.compare_digest(
                    token.encode("utf-8"), _server_token.encode("utf-8")
                )
            ):
                # The shared data-plane token is not a registry credential.
                token = ""
            status, msg, detail = 403, "", ""
            claims = None
            # A presented credential that fails verification is refused even
            # in warn mode (as on send); only a missing token or a missing
            # grant is warn-and-continue.
            credential_failed = False
            if not token:
                status, msg = 401, "a2a read: missing Bearer token"
            else:
                try:
                    import jwt as _jwt  # noqa: PLC0415

                    claimed = (
                        _jwt.decode(token, options={"verify_signature": False}).get(
                            "sub", ""
                        )
                        or ""
                    )
                    claims = _registry_verifier.authorize(token, claimed)
                except registry_auth.HumanAssertionError as exc:
                    status, msg, credential_failed = (
                        401,
                        "a2a read: human assertion rejected",
                        True,
                    )
                    detail = str(exc)
                except Exception as exc:  # noqa: BLE001 - any verification failure is a 403
                    status, msg, credential_failed = (
                        403,
                        "a2a read: token rejected",
                        True,
                    )
                    detail = str(exc)
                else:
                    sub = claims.get("sub", "") or ""
                    if not sub:
                        claims = None
                        status, msg, credential_failed = (
                            403,
                            "a2a read: token has no sub",
                            True,
                        )
                    elif (
                        _grants_verifier is not None
                        and not registry_auth.claims_are_human(claims)
                    ):
                        ok, gstatus, gmsg, gdetail, _fail_closed = (
                            self._a2a_receive_grant(sub, claims)
                        )
                        if not ok:
                            status = gstatus if gstatus is not None else 403
                            msg = gmsg
                            credential_failed = _fail_closed
                            detail = gdetail
                    if claims is not None and not msg:
                        self._cached_agent_id = sub
                        return True
            if credential_failed or _config.get_a2a_auth_enforce(data_dir):
                logger.warning(
                    "a2a read refused for %s: %s (%s)", path, msg, detail or "-"
                )
                self._send_json(status, {"error": msg})
                return False
            logger.warning(
                "a2a read verify-and-warn: allowing unverified read of %s: %s (%s)",
                path,
                msg,
                detail or "-",
            )
            return True

        @staticmethod
        def _is_admin_route(method: str, path: str) -> bool:
            """Return True for admin write routes (#154).

            These are gated exclusively by :meth:`_check_admin_token` (the
            dedicated admin token, or the server token as a fallback) and are
            deliberately exempt from the data-plane :meth:`_check_token` gate so
            that gating the admin surface never locks the data plane.
            ``path`` has already had any trailing slash stripped by the caller.
            """
            if method == "DELETE" and path.startswith("/collections/"):
                # DELETE /collections/{id} (archive) is admin; the grants
                # revoke sub-path (DELETE /collections/{id}/grants/{agent})
                # stays on the data plane.
                rest = path[len("/collections/") :]
                return bool(rest) and "/" not in rest
            if method == "GET" and path == "/a2a/admin/channel-acl":
                return True
            if method != "POST":
                return False
            if path == "/shelves" or path.startswith("/shelves/"):
                return True
            if path == "/collections":
                return True
            if path.startswith("/collections/") and path.endswith("/index"):
                return True
            return path in (
                "/a2a/admin/delete-channel",
                "/a2a/admin/rename-channel",
                "/a2a/admin/supersede-message",
                "/a2a/admin/prune-receipts",
                "/a2a/admin/set-channel-acl",
            )

        def _channel_aliases(self) -> dict:
            """Admin channel aliases (old -> new), read once per request."""
            if data_dir is None:
                return {}
            from .admin import A2AAdminState  # noqa: PLC0415

            return A2AAdminState(data_dir).channel_aliases()

        def _resolve_channel_acl(
            self, channel: str, aliases: dict | None = None
        ) -> dict:
            """Resolve the effective ACL for ``channel`` (R-ALIAS, fail closed).

            A renamed channel keeps its ACL: the ACL entries of the channel
            itself, of its canonical name and of every name aliased into that
            canonical name are all consulted, and the MOST restrictive one
            wins (a restricted list intersects with any other restricted
            list; an open ``["*"]`` yields to a restricted one).
            """
            from . import config as _cfg  # noqa: PLC0415
            from .admin import alias_canonical  # noqa: PLC0415

            if aliases is None:
                aliases = self._channel_aliases()
            canonical = alias_canonical(aliases, channel)
            names = {channel, canonical}
            names.update(
                k for k in aliases if alias_canonical(aliases, k) == canonical
            )
            merged: dict = {}
            for dim in ("read", "post"):
                allowed: list | None = None  # None == open
                for name in sorted(names):
                    lst = _cfg.get_acl(name, data_dir=data_dir).get(dim)
                    if not isinstance(lst, list):
                        lst = []
                    if lst == ["*"]:
                        continue
                    allowed = (
                        list(lst)
                        if allowed is None
                        else [x for x in allowed if x in lst]
                    )
                merged[dim] = ["*"] if allowed is None else allowed
            return merged

        def _acl_allows(self, acl: dict, action: str) -> bool:
            """R-ID / R-CLOSED: decide from the verified token ``sub`` only."""
            allowlist = acl.get(action)
            if not isinstance(allowlist, list):
                return False
            if allowlist == ["*"]:
                return True
            caller = self._get_authenticated_agent_id()
            if caller is None:
                return False
            return caller in allowlist

        def _can_read_channel(self, channel: str, acl_map: dict | None = None) -> bool:
            """True when the verified caller may read ``channel``.

            ``acl_map`` is an optional ``{channel: resolved_acl}`` map resolved
            once per request by the caller (R-ONCE); missing entries are
            resolved on demand and stored back into the map.
            """
            if acl_map is None:
                acl = self._resolve_channel_acl(channel)
            else:
                acl = acl_map.get(channel)
                if acl is None:
                    acl = acl_map[channel] = self._resolve_channel_acl(channel)
            return self._acl_allows(acl, "read")

        def _resolve_thread_membership(
            self, thread: str, membership_map: dict
        ) -> tuple[bool, set[str]]:
            """Resolve thread membership once per request (R-ONCE).

            Returns ``(has_membership, members_set)`` where ``has_membership`` is
            True if the thread has any membership rows at all, and ``members_set``
            is the set of active member principal_ids. If the thread has no
            membership rows, returns ``(False, set())`` and the thread is open.

            ``membership_map`` is a ``{thread: (has_membership, members_set)}`` map
            resolved once per request by the caller; missing entries are resolved
            on demand and stored back into the map.

            All DB work runs on the service loop thread to respect SQLite
            thread-affinity.
            """
            if thread in membership_map:
                return membership_map[thread]
            if data_dir is None:
                membership_map[thread] = (False, set())
                return False, set()

            async def _resolve():
                from .a2a_membership import MembershipStore  # noqa: PLC0415

                store = MembershipStore(data_dir)
                try:
                    key = await service.thread_membership_key(store, thread, data_dir)
                    has_any = await store.has_any_membership(key)
                    if not has_any:
                        return False, set()
                    members = await store.list_active_members(key)
                    members_set = {m.principal_id for m in members}
                    return True, members_set
                finally:
                    await store.close()

            has_membership, members_set = runner.run(_resolve())
            membership_map[thread] = (has_membership, members_set)
            return has_membership, members_set

        def _can_read_thread_by_membership(
            self, thread: str, membership_map: dict
        ) -> bool:
            """True when the verified caller may read ``thread`` based on membership.

            A thread with no membership rows (has_membership=False) is open to all.
            A thread with membership rows is readable only by its active members,
            identified by the verified token ``sub``. A caller with no verified
            sub is a non-member.

            When no registry verifier is configured (standalone), the membership
            gate does not apply and the thread is open to all.
            """
            if _registry_verifier is None:
                return True
            has_membership, members_set = self._resolve_thread_membership(
                thread, membership_map
            )
            if not has_membership:
                return True
            caller = self._get_authenticated_agent_id()
            if caller is None:
                return False
            return caller in members_set

        def _enforce_thread_membership_read(
            self, thread: str, membership_map: dict | None = None
        ) -> bool:
            """Enforce thread membership read gate.

            Returns True when allowed. Returns False AND writes the 403, so
            the caller must return at once. A thread with no membership rows
            passes through. A thread with membership rows requires the caller
            to be an active member (verified token ``sub``).
            """
            if membership_map is None:
                membership_map = {}
            if not self._can_read_thread_by_membership(thread, membership_map):
                self._send_json(403, {"error": "thread membership: read denied"})
                return False
            return True

        def _enforce_channel_acl(
            self, channel: str, action: str, acl_map: dict | None = None
        ) -> bool:
            """Enforce the channel ACL for ``action`` (``read`` or ``post``).

            Returns True when allowed. Returns False AND writes the 403, so
            the caller must return at once. Identity is the verified token
            ``sub`` only; no token on a restricted channel is a DENY.
            """
            if acl_map is None:
                acl = self._resolve_channel_acl(channel)
            else:
                acl = acl_map.get(channel)
                if acl is None:
                    acl = acl_map[channel] = self._resolve_channel_acl(channel)
            if self._acl_allows(acl, action):
                return True
            self._send_json(403, {"error": f"channel ACL: {action} denied"})
            return False

        def _filter_readable(
            self,
            msgs: list,
            acl_map: dict,
            aliases: dict,
            membership_map: dict | None = None,
        ) -> list:
            """Keep the rows whose channel the verified caller may read.

            ``acl_map``, ``aliases``, and ``membership_map`` are resolved once per
            request/poll and shared across every row (R-ONCE). The channel of a
            row is its ``thread``; a missing or non-string thread has no channel
            to match and is dropped (fail closed).

            A row passes if BOTH the channel ACL allows read AND the thread
            membership gate allows read (open threads pass the membership gate).
            """
            if membership_map is None:
                membership_map = {}
            kept = []
            for m in msgs:
                channel = m.get("thread")
                if not isinstance(channel, str) or not channel:
                    continue
                if channel not in acl_map:
                    acl_map[channel] = self._resolve_channel_acl(channel, aliases)
                if self._can_read_channel(
                    channel, acl_map
                ) and self._can_read_thread_by_membership(channel, membership_map):
                    kept.append(m)
            return kept

        def _check_admin_token(self) -> bool:
            """Return True when the request carries the correct admin token.

            The expected admin token is the dedicated ``admin_token`` when set,
            otherwise it falls back to the data-plane ``server_token`` (#154
            migration path). This keeps the admin surface independent of the
            data plane: an operator can gate admin (via ``admin_token``) while
            leaving data/A2A endpoints open, and a data-plane-only caller
            (holding only the server token) cannot run admin ops once an admin
            token is configured.

            Admin endpoints FAIL CLOSED: if neither token is configured, all
            admin requests return 403. This is the inverse of ``_check_token``
            which passes everything through when no token is configured.
            Returns False and writes the error response when auth fails; the
            caller must return immediately in that case.
            """
            expected = _admin_token or _server_token
            if not expected:
                self._send_json(
                    403,
                    {
                        "error": "admin surface requires a configured admin or server token"
                    },
                )
                return False
            auth = self.headers.get("Authorization", "")
            if (
                auth.startswith("Bearer ")
                and auth[len("Bearer ") :].strip() == expected
            ):
                return True
            self._send_json(401, {"error": "Unauthorized"})
            return False

        def _apply_token_binding(
            self, identity: str | None, project: str | None
        ) -> tuple[str | None, bool]:
            """Apply optional registry-token project binding for data endpoints.

            When a registry verifier is configured AND the request carries an
            Authorization Bearer token, the token is verified (returning 403
            and ``False`` on failure; callers must check the bool before
            continuing).  On success the ``project_id`` claim from the
            verified token, if present, OVERRIDES the request-supplied
            ``project`` value (anti-spoof: request-supplied values are ignored
            when a token is present).  A grants verifier, when present,
            additionally requires an active grant for ``(sub, project_id)``
            when a project binding is found; a missing grant yields 403.

            When NO token is presented the call is a no-op: the original
            ``project`` is returned unchanged and ``True`` is returned.

            ``identity`` (the request's ``agent``/``created_by`` field) is
            accepted for symmetry but NOT compared against ``sub``: for data
            endpoints the agent field names a target shelf, not the caller
            (the taOS proxy writes the ``user-memory`` shelf under its own
            controller token). The token's own ``sub`` is used for the
            authorize check, which still enforces signature, issuer, and
            revocation; whether ``sub`` may act on a given shelf is the
            deferred identity-keying work, not this layer.

            Returns ``(resolved_project, ok)`` where ``ok=False`` means the
            response has already been written and the caller must return. The
            token-derived project (the verified ``project_id`` claim, or
            ``None`` for a tokenless or global-token request) is also stashed
            on ``self._token_project`` for handlers that must scope purely on
            the token, never on the body-supplied project (see
            ``_handle_task_create``'s ``depends_on`` guard). It is reset to
            ``None`` on every call so a keep-alive connection cannot leak a
            prior request's binding.
            """
            self._token_project = None
            if _registry_verifier is None:
                return project, True
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                # No token presented: leave behaviour exactly as before.
                return project, True
            token = auth[len("Bearer ") :].strip()
            if not token:
                return project, True
            from . import registry_auth as _ra  # noqa: PLC0415

            # Peek at sub without verifying signature (only to satisfy the
            # authorize(token, claimed_from) API when the request has no
            # identity field).  The real signature check happens inside
            # authorize(); a bad token will still fail there.
            raw_sub: str = ""
            try:
                import jwt as _jwt  # noqa: PLC0415

                unverified = _jwt.decode(token, options={"verify_signature": False})
                raw_sub = unverified.get("sub", "") or ""
            except Exception:  # noqa: BLE001
                pass
            claimed_identity = raw_sub
            try:
                claims = _registry_verifier.authorize(token, claimed_identity)
            except _ra.AuthError as exc:
                self._send_json(403, {"error": f"registry auth: {exc}"})
                return None, False
            verified_project = claims.get("project_id")
            self._token_project = verified_project
            if verified_project is not None:
                project = verified_project
            # Token proves identity; a grant proves permission. Any verified
            # token, project-bound or global, must hold an active grant when
            # the grants verifier is configured. Tokenless requests stay
            # unchanged (no-lockout). Caught by the #744 e2e: the previous
            # gate only fired when the token carried a project_id claim, so
            # a grant-less GLOBAL token could still write.
            if _grants_verifier is not None and not _ra.claims_are_human(claims):
                sub = claims.get("sub", "")
                try:
                    if not _grants_verifier.has_grant(sub, project_id=verified_project):
                        scope_desc = (
                            f"({sub!r}, project {verified_project!r})"
                            if verified_project is not None
                            else repr(sub)
                        )
                        self._send_json(
                            403,
                            {
                                "error": f"registry auth: no active grant for {scope_desc}"
                            },
                        )
                        return None, False
                except _ra.AuthError as exc:
                    self._send_json(403, {"error": f"registry auth: {exc}"})
                    return None, False
            return project, True

        # ----- routing -----------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802 - stdlib signature
            self._dispatch("GET")

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch("PATCH")

        def _dispatch(self, method: str) -> None:
            parts = urlsplit(self.path)
            path = parts.path.rstrip("/") or "/"
            query = parse_qs(parts.query)
            self._raw_qs = parts.query
            self._cached_agent_id = _UNRESOLVED
            self._no_access_log = False
            # The one data route without the server token: the signature of the
            # registry on the list is the credential.
            if method == "POST" and path == "/a2a/names":
                self._handle_a2a_names()
                return
            # Token gate: check before routing so even unknown paths are
            # protected (prevents enumeration without a token). Admin write
            # routes are exempt here (#154): they enforce their own, stricter
            # ``_check_admin_token`` (fail-closed) using the dedicated admin
            # token, so they must NOT also require the data-plane server token
            # -- that coupling is what previously forced a data-plane lockout
            # to run an admin op.
            if not self._is_admin_route(method, path) and not self._check_token(path):
                self._send_json(401, {"error": "Unauthorized"})
                return
            if method == "GET" and not self._require_a2a_reader(path):
                return
            try:
                if method == "GET" and path in ("/", "/ui"):
                    if _serve_dashboard:
                        self._serve_spa()
                    else:
                        self._send_json(
                            404, {"error": "dashboard disabled (managed_by=taos)"}
                        )
                elif method == "GET" and path == "/health":
                    from .vector_memory import process_vector_state  # noqa: PLC0415

                    # "status" and "version" are the existing contract (taOS and
                    # the dashboard consume both); "commit" and "commit_source"
                    # mirror GET /version; "capabilities" is additive.
                    build = capabilities.build_info()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "version": __version__,
                            "commit": build["commit"],
                            "commit_source": build["commit_source"],
                            "capabilities": capabilities.capabilities(),
                            # Secret sealing state, the enum only (ready, spooled,
                            # unavailable, or unknown before any store is open).
                            # Reason, counts and fix text stay off this
                            # unauthenticated route; status is not degraded by it.
                            "sealing": keywrap.process_sealing_state(),
                            # Yes or no: a secret was blanked for good since start.
                            "sealing_redacted": keywrap.process_redacted(),
                            # Can vector search see every memory (on, unknown,
                            # hidden_unclear, reindex_needed, rebuild_unfinished,
                            # off)?
                            "vectors": process_vector_state(),
                        },
                    )
                elif method == "GET" and path == "/version":
                    self._send_json(200, capabilities.version_payload())
                elif method == "GET" and path == "/controls":
                    self._handle_controls_get()
                elif method == "POST" and path == "/controls":
                    self._handle_controls_post()
                elif method == "GET" and path == "/generator-profile":
                    self._handle_generator_profile_get(query)
                elif method == "POST" and path == "/generator-profile":
                    self._handle_generator_profile_post()
                elif method == "GET" and path == "/stats":
                    self._handle_stats(query)
                elif method == "GET" and path == "/memories":
                    self._handle_memories(query)
                elif method == "GET" and path == "/graph":
                    self._handle_graph(query)
                elif method == "GET" and path == "/graph/activations":
                    self._handle_graph_activations(query)
                elif method == "GET" and path == "/search":
                    self._handle_search_get(query)
                elif method == "POST" and path == "/search":
                    self._handle_search_post()
                elif method == "POST" and path == "/answer-context":
                    self._handle_answer_context_post()
                elif method == "POST" and path == "/ingest":
                    self._handle_ingest()
                elif method == "POST" and path == "/ingest/batch":
                    self._handle_ingest_batch()
                elif method == "POST" and path == "/refs/fetch":
                    self._handle_refs_fetch()
                elif method == "GET" and path == "/projects":
                    self._handle_list_projects()
                elif method == "GET" and path == "/shelves":
                    self._handle_list_shelves(query)
                elif method == "GET" and path == "/pending":
                    self._handle_pending(query)
                elif method == "POST" and path == "/pending/resolve":
                    self._handle_pending_resolve()
                elif method == "POST" and path == "/a2a/send":
                    self._handle_a2a_send()
                elif method == "POST" and path == "/a2a/import":
                    self._handle_a2a_import()
                elif method == "GET" and path == "/a2a/channels":
                    self._handle_a2a_channels(query)
                elif method == "GET" and path == "/a2a/census":
                    self._handle_a2a_census(query)
                elif method == "GET" and path == "/a2a/members":
                    self._handle_a2a_members(query)
                elif method == "GET" and path == "/a2a/messages":
                    self._handle_a2a_messages(query)
                elif method == "GET" and path == "/a2a/search":
                    self._handle_a2a_search(query)
                elif method == "GET" and path == "/a2a/mentions":
                    self._handle_a2a_mentions(query)
                elif method == "GET" and path == "/a2a/inbox":
                    self._handle_a2a_inbox(query)
                elif method == "POST" and path == "/a2a/inbox/advance":
                    self._handle_a2a_inbox_advance()
                elif method == "POST" and path == "/a2a/ack":
                    self._handle_a2a_ack()
                elif method == "POST" and path == "/a2a/link/claim":
                    self._handle_a2a_link_claim(query)
                elif method == "POST" and path == "/a2a/link/heartbeat":
                    self._handle_a2a_link_heartbeat(query)
                elif (
                    method == "POST"
                    and path.startswith("/a2a/inbox/")
                    and path.endswith("/state")
                ):
                    self._handle_a2a_inbox_state(
                        path[len("/a2a/inbox/") : -len("/state")], query
                    )
                elif method == "GET" and path == "/a2a/inbox/unhandled":
                    self._handle_a2a_inbox_unhandled(query)
                elif method == "GET" and path == "/a2a/inbox/stream":
                    # The handler writes 401/403/409 itself and raises for a
                    # bad parameter (400, answered by the router); the stream
                    # sends its own 200. Nothing is left to send here.
                    if self._handle_a2a_inbox_stream(query):
                        return
                elif method == "GET" and path == "/a2a/stream":
                    self._handle_a2a_stream(query)
                    return  # SSE response already sent; skip _send_json error path
                elif method == "POST" and path == "/a2a/threads":
                    self._handle_a2a_create_thread()
                elif method == "GET" and path == "/a2a/threads":
                    self._handle_a2a_threads(query)
                elif method == "GET" and path.startswith("/a2a/threads/"):
                    rest = path[len("/a2a/threads/") :]
                    if rest.endswith("/members"):
                        thread = rest[: -len("/members")]
                        if not thread:
                            self._send_json(404, {"error": "thread name required"})
                        else:
                            self._handle_a2a_list_members(thread, query)
                    else:
                        if rest.endswith("/messages"):
                            thread = rest[: -len("/messages")]
                        else:
                            thread = rest
                        if not thread:
                            self._send_json(404, {"error": "thread name required"})
                        else:
                            thread = unquote(thread)
                            self._handle_a2a_thread_messages(thread, query)
                elif (
                    method == "POST"
                    and path.startswith("/a2a/threads/")
                    and path.endswith("/members")
                ):
                    rest = path[len("/a2a/threads/") :]
                    thread = rest[: -len("/members")]
                    if not thread:
                        self._send_json(404, {"error": "thread name required"})
                    else:
                        self._handle_a2a_add_member(thread)
                elif (
                    method == "DELETE"
                    and path.startswith("/a2a/threads/")
                    and "/members/" in path
                ):
                    rest = path[len("/a2a/threads/") :]
                    sep = "/members/"
                    idx = rest.index(sep)
                    thread = rest[:idx]
                    principal = unquote(rest[idx + len(sep) :])
                    if not thread or not principal:
                        self._send_json(
                            404, {"error": "thread name and principal required"}
                        )
                    else:
                        self._handle_a2a_remove_member(thread, principal)
                # ----- A2A receipt endpoints --------------------------------
                elif method == "POST" and path == "/a2a/receipts":
                    self._handle_a2a_receipts_delivered()
                elif method == "PATCH" and path == "/a2a/receipts":
                    self._handle_a2a_receipts_seen()
                elif (
                    method == "GET"
                    and path.startswith("/a2a/messages/")
                    and path.endswith("/receipts")
                ):
                    msg_id = path[len("/a2a/messages/") : -len("/receipts")]
                    self._handle_a2a_message_receipts(msg_id, query)
                elif method == "GET" and path == "/a2a/receipts":
                    self._handle_a2a_receipts(query)
                elif method == "POST" and path == "/a2a/admin/prune-receipts":
                    self._handle_admin_a2a_prune_receipts()
                elif (
                    method == "POST"
                    and path.startswith("/a2a/alarms/")
                    and path.endswith("/clear")
                ):
                    key = path[len("/a2a/alarms/") : -len("/clear")]
                    self._handle_a2a_alarms_clear(key)
                # Task graph endpoints -- prefix matching for /tasks/{id} paths
                elif method == "POST" and path == "/tasks":
                    self._handle_task_create()
                elif method == "GET" and path == "/tasks":
                    self._handle_task_list(query)
                elif method == "GET" and path == "/tasks/ready":
                    self._handle_task_ready(query)
                elif method == "GET" and path == "/tasks/prime":
                    self._handle_task_prime(query)
                elif method == "GET" and path == "/tasks/edges":
                    self._handle_task_list_edges(query)
                elif method == "POST" and path.startswith("/tasks/"):
                    # /tasks/{id}/edges/remove  or  /tasks/{id}/edges  or  /tasks/{id}
                    rest = path[len("/tasks/") :]
                    if rest.endswith("/edges/remove"):
                        task_id = rest[: -len("/edges/remove")]
                        if not task_id:
                            self._send_json(404, {"error": "task id required"})
                        else:
                            self._handle_task_remove_edge(task_id)
                    elif rest.endswith("/edges"):
                        task_id = rest[: -len("/edges")]
                        if not task_id:
                            self._send_json(404, {"error": "task id required"})
                        else:
                            self._handle_task_add_edge(task_id)
                    else:
                        task_id = rest
                        if not task_id:
                            self._send_json(404, {"error": "task id required"})
                        else:
                            self._handle_task_update(task_id)
                # ----- admin surface: shelf lifecycle ---------------------
                elif method == "POST" and path == "/shelves":
                    self._handle_admin_shelf_create()
                elif method == "POST" and path.startswith("/shelves/"):
                    rest = path[len("/shelves/") :]
                    if rest.endswith("/archive"):
                        shelf_id = rest[: -len("/archive")]
                        if not shelf_id:
                            self._send_json(404, {"error": "shelf id required"})
                        else:
                            self._handle_admin_shelf_archive(shelf_id, query)
                    elif rest.endswith("/unarchive"):
                        shelf_id = rest[: -len("/unarchive")]
                        if not shelf_id:
                            self._send_json(404, {"error": "shelf id required"})
                        else:
                            self._handle_admin_shelf_unarchive(shelf_id)
                    else:
                        self._send_json(404, {"error": f"unknown shelf action: {rest}"})
                # ----- collections ----------------------------------------
                elif method == "GET" and path == "/collections":
                    self._handle_collections_list(query)
                elif method == "GET" and path.startswith("/collections/"):
                    cid = path[len("/collections/") :]
                    if not cid or "/" in cid:
                        self._send_json(404, {"error": "collection id required"})
                    else:
                        self._handle_collections_get(cid)
                elif method == "POST" and path == "/collections":
                    self._handle_collections_create()
                elif method == "POST" and path.startswith("/collections/"):
                    rest = path[len("/collections/") :]
                    if rest.endswith("/index"):
                        self._handle_collections_index(rest[: -len("/index")])
                    elif rest.endswith("/link"):
                        self._handle_collections_link(
                            rest[: -len("/link")], unlink=False
                        )
                    elif rest.endswith("/unlink"):
                        self._handle_collections_link(
                            rest[: -len("/unlink")], unlink=True
                        )
                    elif rest.endswith("/grants"):
                        self._handle_collections_grant(rest[: -len("/grants")])
                    else:
                        self._send_json(
                            404, {"error": f"unknown collection action: {rest}"}
                        )
                elif method == "DELETE" and path.startswith("/collections/"):
                    rest = path[len("/collections/") :]
                    if "/grants/" in rest:
                        cid, _, agent = rest.partition("/grants/")
                        if not cid or not agent:
                            # not agent is a dead branch: _dispatch strips
                            # trailing slashes, so '/grants/' in rest is false
                            # for an empty agent segment.
                            self._send_json(
                                404, {"error": "collection id and agent required"}
                            )
                        else:
                            self._handle_collections_revoke(cid, agent)
                    elif rest and "/" not in rest:
                        self._handle_collections_delete(rest)
                    else:
                        self._send_json(
                            404, {"error": f"unknown collection action: {rest}"}
                        )
                # ----- admin surface: A2A channel admin -------------------
                elif method == "POST" and path == "/a2a/admin/delete-channel":
                    self._handle_admin_a2a_delete_channel()
                elif method == "POST" and path == "/a2a/admin/rename-channel":
                    self._handle_admin_a2a_rename_channel()
                elif method == "POST" and path == "/a2a/admin/supersede-message":
                    self._handle_admin_a2a_supersede_message()
                elif method == "POST" and path == "/a2a/admin/set-channel-acl":
                    self._handle_admin_a2a_set_channel_acl()
                elif method == "GET" and path == "/a2a/admin/channel-acl":
                    self._handle_admin_a2a_get_channel_acl(query)
                elif (
                    method == "GET"
                    and _serve_dashboard
                    and self._try_serve_static(parts.path)
                ):
                    return  # static asset served
                elif (
                    method == "GET"
                    and _serve_dashboard
                    and path.lstrip("/").split("/", 1)[0] not in _API_ROOTS
                ):
                    # SPA routing: unknown non-API paths return index.html.
                    # Unknown paths under an API root fall through to the JSON 404
                    # below so clients (e.g. taOS chat) get a 404 they can act on.
                    self._serve_spa()
                else:
                    self._send_json(404, {"error": f"unknown route: {method} {path}"})
            except _BadRequest as exc:
                self._send_json(400, {"error": str(exc)})
            except a2a_link.LinkRefused as exc:
                payload: dict = {"error": exc.code}
                if exc.count is not None:
                    payload["count"] = exc.count
                self._send_json(exc.status, payload)
            except ValueError as exc:
                # Service-layer validation (e.g. missing agent, bad action).
                self._send_json(400, {"error": str(exc)})
            except PermissionError as exc:
                # Ownership / authorisation denials (e.g. membership checks).
                self._send_json(403, {"error": f"permission: {exc}"})
            except Exception as exc:  # noqa: BLE001 - surface as 500 JSON
                logger.exception("taosmd http: unhandled error for %s %s", method, path)
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        # ----- handlers ----------------------------------------------------
        def _handle_ingest(self) -> None:
            body = self._read_json_body()
            text = body.get("text")
            agent = body.get("agent")
            project = body.get("project")
            if not isinstance(text, str) or not text:
                raise _BadRequest("'text' (non-empty string) is required")
            if not isinstance(agent, str) or not agent:
                raise _BadRequest("'agent' (non-empty string) is required")
            if project is not None and not isinstance(project, str):
                raise _BadRequest("'project' must be a string when provided")
            timestamp = body.get("timestamp")
            if timestamp is not None:
                if isinstance(timestamp, bool) or not isinstance(
                    timestamp, (int, float, str)
                ):
                    raise _BadRequest(
                        "'timestamp' must be a number or string when provided"
                    )
                # Coerce before calling the service so an uncoercible timestamp
                # is a clean 400 here instead of surfacing out of service.ingest.
                try:
                    timestamp = _api._coerce_event_ts(timestamp)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise _BadRequest(
                        f"invalid timestamp: {type(timestamp).__name__}"
                    ) from exc
            role = body.get("role")
            if role is not None and not isinstance(role, str):
                raise _BadRequest("'role' must be a string when provided")
            project, ok = self._apply_token_binding(agent, project)
            if not ok:
                return
            # Validate source_id after token binding so an auth error takes
            # precedence over a malformed source_id (400). Leaves the archive
            # untouched, same contract as the service layer.
            source_id = body.get("source_id")
            if source_id is not None and (
                not isinstance(source_id, str)
                or not source_id
                or len(source_id) > _api._SOURCE_ID_MAX_LEN
            ):
                raise _BadRequest(_api._source_id_reject_message(source_id))
            opts = {"project": project} if project else {}
            # Optional turn fields forwarded verbatim, so /answer-context can
            # rebuild the turn's neighbours and date the session. Plain text
            # stays plain. source_id makes a retried turn idempotent on
            # (shelf, source_id), same contract as /ingest/batch.
            turn_fields = {
                k: body[k]
                for k in (
                    "role",
                    "session_id",
                    "turn_index",
                    "session_date",
                    "source_id",
                )
                if body.get(k) is not None
            }
            transcript = (
                {"role": "unknown", "content": text, **turn_fields}
                if turn_fields
                else text
            )
            call_kwargs: dict = {}
            if timestamp is not None:
                call_kwargs["timestamp"] = timestamp
            if role is not None:
                call_kwargs["role"] = role
            try:
                result = runner.run(
                    service.ingest(
                        transcript,
                        agent=agent,
                        data_dir=data_dir,
                        **opts,
                        **call_kwargs,
                    )
                )
            except ValueError:
                # A ValueError raised inside service.ingest is a server-side
                # failure: return 500 with a generic message and do not leak
                # the internal error text to the client.
                logger.exception("taosmd http: ingest failed for agent %r", agent)
                self._send_json(500, {"error": "ingest failed"})
                return
            self._send_json(200, result)

        def _handle_ingest_batch(self) -> None:
            body = self._read_json_body()
            items = body.get("items")
            agent = body.get("agent")
            project = body.get("project")
            if not isinstance(items, list):
                raise _BadRequest("'items' (list) is required")
            if not isinstance(agent, str) or not agent:
                raise _BadRequest("'agent' (non-empty string) is required")
            if project is not None and not isinstance(project, str):
                raise _BadRequest("'project' must be a string when provided")
            project, ok = self._apply_token_binding(agent, project)
            if not ok:
                return
            opts = {"project": project} if project else {}
            # Per-item shape validation lives in api.ingest_batch and runs
            # before any write; its ValueError surfaces as a 400 here.
            result = runner.run(
                service.ingest_batch(items, agent=agent, data_dir=data_dir, **opts)
            )
            self._send_json(200, result)

        def _handle_refs_fetch(self) -> None:
            body = self._read_json_body()
            ref = body.get("ref")
            agent = body.get("agent")
            if not isinstance(ref, dict):
                raise _BadRequest("'ref' (object) is required")
            if not isinstance(agent, str) or not agent:
                raise _BadRequest("'agent' (non-empty string) is required")
            result = runner.run(
                service.fetch_by_ref(ref=ref, agent=agent, data_dir=data_dir)
            )
            self._send_json(200, result)

        def _handle_search_post(self) -> None:
            body = self._read_json_body()
            query = body.get("query")
            agent = body.get("agent")
            limit = body.get("limit", 5)
            project = body.get("project")
            also_include = body.get("also_include")
            mode = body.get("mode")
            collections = body.get("collections")
            collection = body.get("collection")
            collections_only = body.get("collections_only", False)
            project, ok = self._apply_token_binding(agent, project)
            if not ok:
                return
            self._do_search(
                query,
                agent,
                limit,
                project,
                also_include,
                mode,
                collections,
                collection,
                collections_only,
            )

        def _handle_search_get(self, qs: dict) -> None:
            query = (qs.get("q") or qs.get("query") or [None])[0]
            agent = (qs.get("agent") or [None])[0]
            limit = (qs.get("limit") or [5])[0]
            project = (qs.get("project") or [None])[0]
            # Comma-separated list in the query string, e.g. also_include=a,b
            ai_raw = (qs.get("also_include") or [None])[0]
            also_include = [s for s in ai_raw.split(",") if s] if ai_raw else None
            mode = (qs.get("mode") or [None])[0]
            # Collection scoping: ?collection=<id> or ?collections=a,b, plus
            # ?collections_only=true to exclude conversation memory.
            col_raw = (qs.get("collections") or [None])[0]
            collections = [s for s in col_raw.split(",") if s] if col_raw else None
            collection = (qs.get("collection") or [None])[0]
            co_raw = (qs.get("collections_only") or [None])[0]
            collections_only = co_raw is not None and co_raw.lower() == "true"
            project, ok = self._apply_token_binding(agent, project)
            if not ok:
                return
            self._do_search(
                query,
                agent,
                limit,
                project,
                also_include,
                mode,
                collections,
                collection,
                collections_only,
            )

        def _search_scope_opts(
            self,
            query,
            agent,
            limit,
            project=None,
            also_include=None,
            mode=None,
            collections=None,
            collection=None,
            collections_only=False,
        ):
            """Validate the fields every search-shaped route shares and build the
            scoping options for ``service``. Returns ``(limit_or_None, opts)``.

            One place, so ``/search`` and ``/answer-context`` cannot accept or
            reject different input. ``limit=None`` stays ``None``.
            """
            if not isinstance(query, str) or not query:
                raise _BadRequest("'query' (non-empty string) is required")
            if not isinstance(agent, str) or not agent:
                raise _BadRequest("'agent' (non-empty string) is required")
            if project is not None and not isinstance(project, str):
                raise _BadRequest("'project' must be a string when provided")
            if also_include is not None and not (
                isinstance(also_include, list)
                and all(isinstance(s, str) for s in also_include)
            ):
                raise _BadRequest(
                    "'also_include' must be a list of strings when provided"
                )
            limit_i = None
            if limit is not None:
                try:
                    limit_i = int(limit)
                except (TypeError, ValueError) as exc:
                    raise _BadRequest("'limit' must be an integer") from exc
            if mode is not None and not isinstance(mode, str):
                raise _BadRequest("'mode' must be a string when provided")
            if collection is not None and not isinstance(collection, str):
                raise _BadRequest("'collection' must be a string when provided")
            if collections is not None and not (
                isinstance(collections, list)
                and all(isinstance(s, str) for s in collections)
            ):
                raise _BadRequest(
                    "'collections' must be a list of strings when provided"
                )
            all_collections = list(collections or [])
            if collection and collection not in all_collections:
                all_collections.append(collection)
            opts: dict = {}
            if project:
                opts["project"] = project
            if also_include:
                opts["also_include"] = also_include
            if mode:
                opts["mode"] = mode
            if all_collections:
                opts["collections"] = all_collections
            if collections_only:
                opts["collections_only"] = True
            return limit_i, opts

        def _do_search(
            self,
            query,
            agent,
            limit,
            project=None,
            also_include=None,
            mode=None,
            collections=None,
            collection=None,
            collections_only=False,
        ) -> None:
            limit_i, opts = self._search_scope_opts(
                query,
                agent,
                limit,
                project,
                also_include,
                mode,
                collections,
                collection,
                collections_only,
            )
            if limit_i is None:
                raise _BadRequest("'limit' must be an integer")
            hits = runner.run(
                service.search(
                    query, agent=agent, data_dir=data_dir, limit=limit_i, **opts
                )
            )
            self._send_json(200, {"hits": hits})

        def _handle_answer_context_post(self) -> None:
            body = self._read_json_body()
            query = body.get("query")
            agent = body.get("agent")
            project, ok = self._apply_token_binding(agent, body.get("project"))
            if not ok:
                return
            limit_i, opts = self._search_scope_opts(
                query,
                agent,
                body.get("limit"),
                project,
                body.get("also_include"),
                body.get("mode"),
                body.get("collections"),
                body.get("collection"),
                body.get("collections_only", False),
            )
            budget = body.get("budget_tokens")
            from .answer_context import MAX_LIMIT  # noqa: PLC0415

            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
                raise _BadRequest("'budget_tokens' (non-negative integer) is required")
            if budget > _ANSWER_CONTEXT_MAX_BUDGET:
                raise _BadRequest(
                    f"'budget_tokens' must be <= {_ANSWER_CONTEXT_MAX_BUDGET}"
                )
            for name in ("reasoning_reserve", "answer_reserve"):
                if name in body:
                    raise _BadRequest(
                        f"'{name}' is not a parameter: 'budget_tokens' is the evidence "
                        "budget, so subtract reserves before calling (default_budget_tokens)"
                    )
            if "neighbors" in body:
                if (
                    isinstance(body["neighbors"], bool)
                    or not isinstance(body["neighbors"], int)
                    or body["neighbors"] < 0
                ):
                    raise _BadRequest("'neighbors' must be a non-negative integer")
                opts["neighbors"] = body["neighbors"]
            if limit_i is not None:
                if limit_i < 1:
                    raise _BadRequest("'limit' must be a positive integer")
                if limit_i > MAX_LIMIT:
                    raise _BadRequest(f"'limit' must be <= {MAX_LIMIT}")
                opts["limit"] = limit_i
            if "include_facts" in body:
                if not isinstance(body["include_facts"], bool):
                    raise _BadRequest("'include_facts' must be a boolean")
                opts["include_facts"] = body["include_facts"]
            if body.get("now") is not None:
                if isinstance(body["now"], bool) or not isinstance(
                    body["now"], (int, float, str)
                ):
                    raise _BadRequest("'now' must be a date string or unix seconds")
                opts["now"] = body["now"]
            if "grow" in body:
                if not isinstance(body["grow"], bool):
                    raise _BadRequest("'grow' must be a boolean")
                opts["grow"] = body["grow"]
            result = runner.run(
                service.answer_context(
                    query, agent=agent, data_dir=data_dir, budget_tokens=budget, **opts
                )
            )
            self._send_json(200, result)

        def _handle_list_projects(self) -> None:
            projects = runner.run(service.list_projects(data_dir=data_dir))
            self._send_json(200, {"projects": projects})

        def _handle_controls_get(self) -> None:
            from taosmd import config as _config, controls as _controls  # noqa: PLC0415

            self._send_json(
                200,
                {
                    "settings": _config.get_controls(data_dir=data_dir),
                    "schema": _controls.controls_schema(),
                },
            )

        def _handle_controls_post(self) -> None:
            from taosmd import config as _config, controls as _controls  # noqa: PLC0415

            body = self._read_json_body()
            preset = body.get("preset")
            if preset:
                p = _controls.PRESETS.get(preset)
                if not p:
                    self._send_json(400, {"error": f"unknown preset: {preset!r}"})
                    return
                updates = dict(p["values"])
            else:
                vals = body.get("values")
                updates = vals if isinstance(vals, dict) else body
            if not isinstance(updates, dict) or not updates:
                self._send_json(
                    400,
                    {
                        "error": "body must be {control_id: value}, {values: {...}}, or {preset: id}"
                    },
                )
                return

            # Route the read-modify-write through the single service loop so it
            # serialises with ensure_agent (and every other config writer),
            # closing the lost-update race that direct request-thread mutation
            # left open (audit M3).
            async def _apply_controls():
                errs = {}
                for cid, val in updates.items():
                    try:
                        _config.set_control(cid, val, data_dir=data_dir)
                    except ValueError as exc:
                        errs[cid] = str(exc)
                return errs, _config.get_controls(data_dir=data_dir)

            errors, settings = runner.run(_apply_controls())
            self._send_json(
                400 if errors else 200,
                {
                    "settings": settings,
                    "errors": errors,
                },
            )

        def _handle_generator_profile_get(self, query) -> None:
            from taosmd import (
                generator_profiles as _gp,
                config as _cfg,
                agents as _agents,
            )  # noqa: PLC0415

            raw = query.get("agent")
            agent = raw[0] if isinstance(raw, list) else raw
            profiles = [
                {
                    "id": p.id,
                    "label": p.label,
                    "workload": p.workload,
                    "models": p.models,
                }
                for p in _gp.list_profiles()
            ]
            active, scope = None, "global"
            if agent:
                try:
                    pid = _agents.get_agent_generator_profile(agent, data_dir=data_dir)
                except Exception:
                    pid = None
                if pid:
                    active, scope = pid, agent
            if active is None:
                active = (
                    _cfg.get_generator_profile(data_dir=data_dir)
                    or _gp.default_profile_id()
                )
            self._send_json(
                200, {"profiles": profiles, "active": active, "scope": scope}
            )

        def _handle_generator_profile_post(self) -> None:
            from taosmd import (
                generator_profiles as _gp,
                config as _cfg,
                agents as _agents,
            )  # noqa: PLC0415

            body = self._read_json_body()
            pid = body.get("profile_id")
            agent = body.get("agent")
            if not pid or _gp.get_profile(pid) is None:
                self._send_json(400, {"error": f"unknown profile: {pid!r}"})
                return

            # Serialise the write on the service loop so a per-agent profile
            # write and a concurrent ensure_agent (on /ingest) can't lose each
            # other's update (audit M3).
            async def _apply_profile():
                if agent:
                    _agents.set_agent_generator_profile(agent, pid, data_dir=data_dir)
                else:
                    _cfg.set_generator_profile(pid, data_dir=data_dir)

            try:
                runner.run(_apply_profile())
            except (_agents.AgentNotFoundError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            profiles = [
                {
                    "id": p.id,
                    "label": p.label,
                    "workload": p.workload,
                    "models": p.models,
                }
                for p in _gp.list_profiles()
            ]
            if agent:
                active, scope = pid, agent
            else:
                active, scope = pid, "global"
            self._send_json(
                200, {"profiles": profiles, "active": active, "scope": scope}
            )

        def _handle_stats(self, qs: dict) -> None:
            scope = (qs.get("scope") or [None])[0]
            result = runner.run(service.dashboard_stats(scope=scope, data_dir=data_dir))
            self._send_json(200, result)

        def _handle_memories(self, qs: dict) -> None:
            scope = (qs.get("scope") or [None])[0]
            limit = (qs.get("limit") or [_MEMORY_DEFAULT_LIMIT])[0]
            try:
                limit_i = int(limit)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            if limit_i < 0:
                raise _BadRequest("'limit' must be a non-negative integer")
            limit_i = min(limit_i, _MEMORY_MAX_LIMIT)
            memories = runner.run(
                service.list_memories(scope=scope, limit=limit_i, data_dir=data_dir)
            )
            self._send_json(200, {"memories": memories})

        def _handle_graph(self, qs: dict) -> None:
            limit = (qs.get("limit") or [300])[0]
            try:
                limit_i = int(limit)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            # Optional time-travel: ?as_of=<finite float epoch> reconstructs the
            # graph as it stood then. Any value that is not a finite number is
            # ignored (current graph), so a malformed scrubber value degrades
            # gracefully rather than 400s. That includes "nan"/"inf"/"-inf",
            # which float() accepts but which would otherwise reach the SQL
            # comparison and silently yield an empty or unfiltered graph.
            as_of_raw = (qs.get("as_of") or [None])[0]
            as_of_f: float | None = None
            if as_of_raw is not None:
                try:
                    parsed = float(as_of_raw)
                except (TypeError, ValueError):
                    parsed = float("nan")
                as_of_f = parsed if math.isfinite(parsed) else None
            result = runner.run(
                service.graph(limit=limit_i, as_of=as_of_f, data_dir=data_dir)
            )
            self._send_json(200, result)

        def _handle_graph_activations(self, qs: dict) -> None:
            since = (qs.get("since") or [None])[0]
            window = (qs.get("window") or [60])[0]
            limit = (qs.get("limit") or [100])[0]
            try:
                since_f = float(since) if since is not None else None
                window_f = float(window)
                limit_i = int(limit)
            except (TypeError, ValueError) as exc:
                raise _BadRequest(
                    "since/window must be numbers and limit an integer"
                ) from exc
            result = runner.run(
                service.graph_activations(
                    since=since_f, window=window_f, limit=limit_i, data_dir=data_dir
                )
            )
            self._send_json(200, result)

        def _handle_list_shelves(self, qs: dict) -> None:
            project = (qs.get("project") or [None])[0]
            if not isinstance(project, str) or not project:
                raise _BadRequest("'project' (non-empty string) is required")
            shelves = runner.run(
                service.list_shelves(project=project, data_dir=data_dir)
            )
            self._send_json(200, {"shelves": shelves})

        def _handle_pending(self, qs: dict) -> None:
            agent = (qs.get("agent") or [None])[0]
            limit = (qs.get("limit") or [20])[0]
            try:
                limit_i = int(limit)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            pending = runner.run(
                service.pending_list(agent=agent, data_dir=data_dir, limit=limit_i)
            )
            self._send_json(200, {"pending": pending})

        def _handle_pending_resolve(self) -> None:
            body = self._read_json_body()
            decision_id = body.get("id")
            decision = body.get("decision")
            note = body.get("note", "")
            if not isinstance(decision_id, str) or not decision_id:
                raise _BadRequest("'id' (non-empty string) is required")
            if decision not in {"accept", "reject", "modify"}:
                raise _BadRequest("'decision' must be one of accept|reject|modify")
            result = runner.run(
                service.pending_resolve(
                    decision_id,
                    decision,
                    note=note or "",
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _handle_a2a_channels(self, qs: dict) -> None:
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            channels = runner.run(service.a2a_channels(data_dir=data_dir))
            # Channel ACL read filter: restricted channels the verified caller
            # may not read are omitted whole (name, members, counts, times).
            acl_map: dict = {}
            channels = [
                c
                for c in channels
                if isinstance(c.get("channel"), str)
                and c["channel"]
                and self._can_read_channel(c["channel"], acl_map)
            ]
            # When each member last wrote is for those who may read the thread.
            # The key is left out: an empty map would say nobody has written.
            membership_map: dict = {}
            for c in channels:
                if not self._can_read_thread_by_membership(
                    c["channel"], membership_map
                ):
                    c.pop("member_last_ts", None)
            self._send_json(200, {"channels": channels})

        def _handle_a2a_census(self, qs: dict) -> None:
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            census = runner.run(service.a2a_sender_census(data_dir=data_dir))
            # Channel ACL read filter: drop the per-channel counts of every
            # channel the verified caller may not read, recompute each total
            # from what is left, and omit senders with nothing left.
            acl_map: dict = {}
            visible: dict = {}
            for sender, entry in census.items():
                per_channel = {
                    chan: n
                    for chan, n in (entry.get("channels") or {}).items()
                    if isinstance(chan, str)
                    and chan
                    and self._can_read_channel(chan, acl_map)
                }
                if per_channel:
                    visible[sender] = {
                        "total": sum(per_channel.values()),
                        "channels": per_channel,
                    }
            self._send_json(200, {"census": visible})

        def _handle_a2a_members(self, qs: dict) -> None:
            _validate_a2a_params(qs, frozenset({"channel"}), self._raw_qs)
            channel = (qs.get("channel") or [None])[0]
            if not channel:
                raise _BadRequest("'channel' query parameter is required")
            if not self._enforce_channel_acl(channel, "read"):
                return
            members = runner.run(
                service.a2a_members(channel=channel, data_dir=data_dir)
            )
            self._send_json(200, {"members": members})

        def _handle_a2a_names(self) -> None:
            """POST /a2a/names -- the signed list of agents and their names.

            Open without a token, so a bad call must stay cheap: the size counts
            before the body is read, the registry is asked for its key only for a list
            that is for this bus, the store is not touched before the signature is
            checked, and refusals share one log line a minute.
            """
            self._no_access_log = True
            try:
                raw = self._read_names_body()
                bus_id = _registry_verifier.bus_id if _registry_verifier is not None else None
                if not bus_id:
                    raise a2a_delivery.NamesRefused(
                        401, "this bus has no registry or no bus id, so it cannot check a name list"
                    )
                names = a2a_delivery.read_name_list(
                    raw, public_key=_registry_verifier.public_key, bus_id=bus_id,
                    is_human=_registry_verifier.is_human,
                )
                result = runner.run(service.a2a_accept_names(names, data_dir=data_dir))
            except a2a_delivery.NamesRefused as exc:
                _names_refusals.refused(str(exc))
                answer: dict = {"error": str(exc)}
                if exc.held is not None:
                    answer["held_revision"] = exc.held
                self._send_json(exc.status, answer)
                return
            except Exception as exc:  # noqa: BLE001 - surface as 500 JSON
                logger.exception("taosmd http: a name list could not be stored")
                self._send_json(500, {"error": type(exc).__name__})
                return
            self._no_access_log = False
            self._send_json(200, result)

        def _read_names_body(self) -> bytes:
            length = self.headers.get("Content-Length") or ""
            self.close_connection = True  # a refused body stays unread
            if not re.fullmatch(r"[0-9]{1,9}", length) or not 0 < int(length) <= a2a_delivery.MAX_BODY_BYTES:
                raise a2a_delivery.NamesRefused(
                    400, f"Content-Length must be 1 to {a2a_delivery.MAX_BODY_BYTES}"
                )
            self.connection.settimeout(10)
            try:
                return self.rfile.read(int(length))
            except OSError as exc:
                raise a2a_delivery.NamesRefused(400, "the body did not arrive") from exc

        def _handle_a2a_send(self) -> None:
            body = self._read_json_body()
            from_ = body.get("from")
            body_text = body.get("body")
            thread = body.get("thread")
            if thread is None:
                thread = "general"
            if not isinstance(thread, str) or not thread:
                raise _BadRequest("'thread' (non-empty string) is required")
            reply_to = body.get("reply_to")
            refs = body.get("refs")
            blocks = body.get("blocks")
            kind = body.get("kind", "chat")
            if kind is None:
                kind = "chat"
            intent = body.get("intent", "request")
            if intent is None:
                intent = "request"
            alarm_key = body.get("alarm_key")
            alarm_fingerprint = body.get("alarm_fingerprint")
            recipient = body.get("recipient")
            if recipient == "":
                recipient = None  # an empty field names nobody
            if recipient is not None and (
                not isinstance(recipient, str) or not recipient.isprintable()
                or len(recipient) > a2a_delivery.MAX_NAME_CHARS
            ):
                raise _BadRequest(
                    f"'recipient' must be printable text of at most {a2a_delivery.MAX_NAME_CHARS} characters"
                )
            sender_verified = False
            if not isinstance(from_, str) or not from_:
                raise _BadRequest("'from' (non-empty string) is required")
            if not isinstance(kind, str) or kind not in _A2A_KINDS:
                raise _BadRequest(
                    f"'kind' must be one of {sorted(_A2A_KINDS)}; got {kind!r}"
                )
            if not isinstance(intent, str) or intent not in _A2A_INTENTS:
                raise _BadRequest(
                    f"'intent' must be one of {sorted(_A2A_INTENTS)}; got {intent!r}"
                )
            # --- Envelope field validation (taOSmd #211) ---
            # refs: optional list of dicts, <=8 items, kind in the enum.
            if refs is not None:
                if not isinstance(refs, list):
                    raise _BadRequest("'refs' must be a list")
                if len(refs) > _A2A_MAX_REFS:
                    raise _BadRequest(f"'refs' must have at most {_A2A_MAX_REFS} items")
                for i, ref in enumerate(refs):
                    if not isinstance(ref, dict):
                        raise _BadRequest(f"'refs[{i}]' must be an object")
                    ref_kind = ref.get("kind")
                    if ref_kind not in _A2A_REF_KINDS:
                        raise _BadRequest(
                            f"'refs[{i}].kind' must be one of {sorted(_A2A_REF_KINDS)}"
                        )
            # blocks: optional list of dicts; no inner schema validation.
            if blocks is not None:
                if not isinstance(blocks, list):
                    raise _BadRequest("'blocks' must be a list")
                for i, block in enumerate(blocks):
                    if not isinstance(block, dict):
                        raise _BadRequest(f"'blocks[{i}]' must be an object")
            # Total serialized message (body+refs+blocks) <= 64KB.
            serialized = json.dumps({"body": body_text, "refs": refs, "blocks": blocks})
            if len(serialized.encode("utf-8")) > _A2A_MAX_MESSAGE_BYTES:
                raise _BadRequest("message (body+refs+blocks) exceeds 64KB limit")
            # Body validation: required when blocks is absent (existing behaviour).
            # Invariant: blocks present => body must be non-empty (body is ALWAYS
            # the flattened plain-text rendering; an empty body with blocks would
            # blind every text consumer including memory/embedding/Librarian).
            if not blocks:
                if not isinstance(body_text, str) or not body_text:
                    raise _BadRequest("'body' (non-empty string) is required")
            else:
                if not isinstance(body_text, str) or not body_text:
                    raise _BadRequest(
                        "'body' (non-empty string) is required when 'blocks' is present"
                    )
            if not self._human_sender_gate(from_):
                return
            # Channel ACL (R-ID): the verified token sub decides, never ``from``.
            # Runs before registry auth and before any side effect.
            if not self._enforce_channel_acl(
                thread if isinstance(thread, str) else str(thread), "post"
            ):
                return
            # Registry auth (opt-in): when a verifier is configured, run the
            # identity + grant checks. Two failure classes:
            #   1. Missing Bearer token -> the only tolerated class in
            #      verify-and-warn mode (agent not migrated yet). Warn-and-
            #      accept (200) when enforce is off; 401 when on.
            #   2. Presented-credential failure (bad signature, issuer
            #      mismatch, revoked id, sub != from) -> always 403 regardless
            #      of the enforce flag. A matched-sub proof that fails is an
            #      active impersonation attempt; tolerating it for migration
            #      keeps the exact attack window open that the design exists to
            #      close.
            # Grant failure (valid token, no active grant) is NOT a credential
            # failure: identity is proven and nothing is being impersonated, so
            # it follows the same warn-or-enforce path as a missing token.
            if _registry_verifier is not None:
                from . import registry_auth  # noqa: PLC0415 - optional path

                auth = self.headers.get("Authorization", "")
                token = (
                    auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
                )

                # Compute warn_reason (None = auth passed) and the status/message
                # to use in enforce mode. Presented-credential failures return
                # immediately; grant failures fall through to the single
                # enforce-or-warn decision below.
                warn_reason: str | None = None
                _reject_status: int = 403
                _reject_msg: str = ""

                if not token:
                    warn_reason = "missing Bearer token"
                    _reject_status = 401
                    _reject_msg = "registry auth: Bearer token required"
                else:
                    try:
                        _send_claims = _registry_verifier.authorize(token, from_)
                        # Proven also when the grant below is missing.
                        sender_verified = True
                    except registry_auth.HumanAssertionError as exc:
                        logger.warning(
                            "human assertion for %r rejected: %s", from_, exc
                        )
                        self._send_json(401, {"error": f"registry auth: {exc}"})
                        return
                    except registry_auth.HumanAuthError as exc:
                        logger.warning("human principal %r rejected: %s", from_, exc)
                        self._send_json(403, {"error": f"registry auth: {exc}"})
                        return
                    except registry_auth.AuthError as exc:
                        # Class 2: presented-credential failure. Always reject,
                        # even in warn mode -- see the comment block above.
                        _registry_url_cfg = _config.get_registry_url(data_dir)
                        _registry_token_cfg = _config.get_registry_token(data_dir)
                        if (
                            _registry_url_cfg is not None
                            and _registry_token_cfg is None
                        ):
                            msg = (
                                "registry auth: registry_token is unset "
                                "(registry_url is set without registry_token; "
                                "set it with `taosmd config set-registry-token ...` "
                                "or clear registry_url)"
                            )
                        else:
                            msg = f"registry auth: {exc}"
                        logger.warning(
                            "a2a auth: rejecting presented-credential failure "
                            "from %r (regardless of enforce mode): %s",
                            from_,
                            msg,
                        )
                        self._send_json(403, {"error": msg})
                        return

                # Grant check: token proves identity; grant proves permission.
                # Human principals (controller sessions) have no registry grant,
                # so the grants check is skipped for them.
                if warn_reason is None and _grants_verifier is not None:
                    if not registry_auth.claims_are_human(_send_claims):
                        try:
                            if not _grants_verifier.has_grant(from_):
                                warn_reason = "no a2a_send grant"
                                _reject_status = 403
                                _reject_msg = (
                                    f"registry auth: no active grant for {from_!r}"
                                )
                        except registry_auth.AuthError as exc:
                            warn_reason = str(exc)
                            _reject_status = 403
                            _reject_msg = f"registry auth: {exc}"
                    else:
                        logger.info(
                            "grants check skipped for human principal %r", from_
                        )

                if warn_reason is not None:
                    enforce = _config.get_a2a_auth_enforce(data_dir)
                    if enforce:
                        self._send_json(_reject_status, {"error": _reject_msg})
                        return
                    logger.warning(
                        "a2a verify-and-warn: accepting unverified post from %r: %s",
                        from_,
                        warn_reason,
                    )
            sender_reads = self._can_read_channel(
                thread
            ) and self._can_read_thread_by_membership(thread, {})
            refusal, result = runner.run(
                service.a2a_guarded_post(
                    [thread],
                    self._get_authenticated_agent_id(),
                    lambda: service.a2a_send(
                        sender=from_,
                        body=body_text,
                        thread=thread,
                        reply_to=reply_to,
                        refs=refs,
                        blocks=blocks,
                        recipient=recipient,
                        kind=kind,
                        intent=intent,
                        alarm_key=alarm_key,
                        alarm_fingerprint=alarm_fingerprint,
                        sender_verified=sender_verified,
                        sender_reads=sender_reads,
                        data_dir=data_dir,
                    ),
                    data_dir=data_dir,
                )
            )
            if refusal is not None:
                self._send_json(refusal[0], {"error": refusal[1]})
                return
            self._send_json(200, result)

        def _handle_a2a_import(self) -> None:
            body = self._read_json_body()
            envelopes = body.get("envelopes")
            if not isinstance(envelopes, list):
                raise _BadRequest("'envelopes' (list) is required")
            if len(envelopes) > _A2A_MAX_IMPORT_BATCH:
                raise _BadRequest(
                    f"'envelopes' must have at most {_A2A_MAX_IMPORT_BATCH} items"
                )
            for envelope in envelopes:
                if not isinstance(envelope, dict):
                    raise _BadRequest("each envelope must be an object")
                from_ = envelope.get("from")
                body_text = envelope.get("body")
                thread = envelope.get("thread", "general") or "general"
                reply_to = envelope.get("reply_to")
                refs = envelope.get("refs")
                blocks = envelope.get("blocks")
                kind = envelope.get("kind", "chat")
                if kind is None:
                    kind = "chat"
                intent = envelope.get("intent", "request")
                if intent is None:
                    intent = "request"
                recipient = envelope.get("recipient")
                if not isinstance(from_, str) or not from_:
                    raise _BadRequest(
                        "'from' (non-empty string) is required in each envelope"
                    )
                if not isinstance(body_text, str) or not body_text:
                    raise _BadRequest(
                        "'body' (non-empty string) is required in each envelope"
                    )
                if not isinstance(thread, str) or not thread:
                    raise _BadRequest(
                        "'thread' (non-empty string) is required in each envelope"
                    )
                if not isinstance(kind, str) or kind not in _A2A_KINDS:
                    raise _BadRequest(
                        f"'kind' must be one of {sorted(_A2A_KINDS)}; got {kind!r}"
                    )
                if not isinstance(intent, str) or intent not in _A2A_INTENTS:
                    raise _BadRequest(
                        f"'intent' must be one of {sorted(_A2A_INTENTS)}; got {intent!r}"
                    )
                if refs is not None:
                    if not isinstance(refs, list):
                        raise _BadRequest("'refs' must be a list")
                    if len(refs) > _A2A_MAX_REFS:
                        raise _BadRequest(
                            f"'refs' must have at most {_A2A_MAX_REFS} items"
                        )
                    for i, ref in enumerate(refs):
                        if not isinstance(ref, dict):
                            raise _BadRequest(f"'refs[{i}]' must be an object")
                        ref_kind = ref.get("kind")
                        if ref_kind not in _A2A_REF_KINDS:
                            raise _BadRequest(
                                f"'refs[{i}].kind' must be one of {sorted(_A2A_REF_KINDS)}"
                            )
                if blocks is not None:
                    if not isinstance(blocks, list):
                        raise _BadRequest("'blocks' must be a list")
                    for i, block in enumerate(blocks):
                        if not isinstance(block, dict):
                            raise _BadRequest(f"'blocks[{i}]' must be an object")
                serialized = json.dumps(
                    {
                        "from": from_,
                        "body": body_text,
                        "thread": thread,
                        "reply_to": reply_to,
                        "refs": refs,
                        "blocks": blocks,
                        "kind": kind,
                        "intent": intent,
                        "recipient": recipient,
                    }
                )
                if len(serialized.encode("utf-8")) > _A2A_MAX_MESSAGE_BYTES:
                    raise _BadRequest("envelope exceeds 64KB limit")
            # Import writes history, so it needs a verified principal in every
            # auth mode: no Bearer token, or no verifier to check one against,
            # is refused before any other check or write.
            _import_auth = self.headers.get("Authorization", "")
            _import_token = (
                _import_auth[len("Bearer ") :].strip()
                if _import_auth.startswith("Bearer ")
                else ""
            )
            if not _import_token or _registry_verifier is None:
                logger.warning("a2a import refused: no verified token")
                self._send_json(401, {"error": _A2A_IMPORT_TOKEN_REQUIRED})
                return
            for _env in envelopes:
                if not self._human_sender_gate(_env.get("from")):
                    return
            # Channel ACL (R-ID, R-ONCE): resolve each distinct channel once and
            # deny the whole batch if any envelope targets a channel the verified
            # caller may not post to. Runs before registry auth and any write.
            _acl_map: dict = {}
            _aliases = self._channel_aliases()
            for env in envelopes:
                _chan = env.get("thread", "general") or "general"
                if _chan not in _acl_map:
                    _acl_map[_chan] = self._resolve_channel_acl(_chan, _aliases)
                if not self._enforce_channel_acl(_chan, "post", _acl_map):
                    return
            if _registry_verifier is not None:
                from . import registry_auth  # noqa: PLC0415

                auth = self.headers.get("Authorization", "")
                token = (
                    auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
                )

                warn_reason: str | None = None
                _reject_status: int = 403
                _reject_msg: str = ""
                token_sub = ""

                if token:
                    try:
                        _first_from = envelopes[0].get("from", "") if envelopes else ""
                        claims = _registry_verifier.authorize(token, _first_from)
                    except registry_auth.HumanAssertionError as exc:
                        logger.warning("human assertion rejected: %s", exc)
                        self._send_json(401, {"error": f"registry auth: {exc}"})
                        return
                    except registry_auth.HumanAuthError as exc:
                        logger.warning("human principal rejected: %s", exc)
                        self._send_json(403, {"error": f"registry auth: {exc}"})
                        return
                    except registry_auth.AuthError as exc:
                        _registry_url_cfg = _config.get_registry_url(data_dir)
                        _registry_token_cfg = _config.get_registry_token(data_dir)
                        if (
                            _registry_url_cfg is not None
                            and _registry_token_cfg is None
                        ):
                            msg = (
                                "registry auth: registry_token is unset "
                                "(registry_url is set without registry_token; "
                                "set it with `taosmd config set-registry-token ...` "
                                "or clear registry_url)"
                            )
                        else:
                            msg = f"registry auth: {exc}"
                        logger.warning(
                            "a2a auth: rejecting presented-credential failure "
                            "(regardless of enforce mode): %s",
                            msg,
                        )
                        self._send_json(403, {"error": msg})
                        return
                    token_sub = claims.get("sub", "") or ""
                    _import_human = registry_auth.claims_are_human(claims)
                    for env in envelopes:
                        if env.get("from") != token_sub:
                            self._send_json(
                                403,
                                {
                                    "error": f"registry auth: token sub {token_sub!r} does not match envelope from {env.get('from')!r}"
                                },
                            )
                            return

                if warn_reason is None and _grants_verifier is not None:
                    if not _import_human:
                        try:
                            if not _grants_verifier.has_grant(token_sub):
                                warn_reason = "no a2a_send grant"
                                _reject_status = 403
                                _reject_msg = (
                                    f"registry auth: no active grant for {token_sub!r}"
                                )
                        except registry_auth.AuthError as exc:
                            warn_reason = str(exc)
                            _reject_status = 403
                            _reject_msg = f"registry auth: {exc}"
                    else:
                        logger.info(
                            "grants check skipped for human principal %r", token_sub
                        )

                if warn_reason is not None:
                    enforce = _config.get_a2a_auth_enforce(data_dir)
                    if enforce:
                        self._send_json(_reject_status, {"error": _reject_msg})
                        return
                    logger.warning(
                        "a2a verify-and-warn: accepting unverified post from %r: %s",
                        token_sub,
                        warn_reason,
                    )
            refusal, result = runner.run(
                service.a2a_guarded_post(
                    [env.get("thread", "general") or "general" for env in envelopes],
                    self._get_authenticated_agent_id(),
                    lambda: service.a2a_import(envelopes, data_dir=data_dir),
                    data_dir=data_dir,
                )
            )
            if refusal is not None:
                self._send_json(refusal[0], {"error": refusal[1]})
                return
            self._send_json(200, result)

        def _handle_a2a_messages(self, qs: dict) -> None:
            _validate_a2a_params(
                qs,
                frozenset({"thread", "since", "limit", "fields", "format"}),
                self._raw_qs,
            )
            thread = (qs.get("thread") or [None])[0]
            since_raw = (qs.get("since") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            fields_raw = (qs.get("fields") or [None])[0]
            fmt = (qs.get("format") or ["json"])[0]
            since = _parse_since(since_raw)
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            if limit_i < 0:
                raise _BadRequest("'limit' must not be negative")
            if fmt not in ("json", "ndjson"):
                raise _BadRequest("'format' must be 'json' or 'ndjson'")
            # Channel ACL read filter: page the feed until ``limit`` readable
            # rows are found, scanning at most ``limit * 5`` rows in total.
            aliases = self._channel_aliases()
            acl_map: dict = {}
            membership_map: dict = {}
            scan_cap = limit_i * 5
            scan = limit_i
            while True:
                raw_count: list = []
                rows = runner.run(
                    service.a2a_feed(
                        thread=thread,
                        since=since,
                        limit=scan,
                        data_dir=data_dir,
                        raw_count=raw_count,
                    )
                )
                messages = self._filter_readable(rows, acl_map, aliases, membership_map)
                if len(messages) >= limit_i or scan >= scan_cap:
                    break
                # Exhausted: the archive returned fewer raw rows than asked
                # for. Judged on the pre-drop count, so a window whose rows
                # were all dropped (deleted channel) keeps widening.
                if (raw_count[0] if raw_count else len(rows)) < scan:
                    break
                scan = min(scan * 2, scan_cap)
            messages = messages[-limit_i:] if limit_i else []
            # Compact mode: ?fields=id,sender,body projects each message down
            # to the named keys so token-frugal consumers (LLM agents) skip
            # framing they never read. Unknown names are ignored, never a 400,
            # so consumers stay forward-compatible across shape changes.
            if fields_raw:
                wanted = [f.strip() for f in fields_raw.split(",") if f.strip()]
                if wanted:
                    messages = [{k: m[k] for k in wanted if k in m} for m in messages]
            if fmt == "ndjson":
                body = "".join(
                    json.dumps(m, ensure_ascii=False) + "\n" for m in messages
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(200, {"messages": messages})

        def _handle_a2a_search(self, qs: dict) -> None:
            _validate_a2a_params(
                qs, frozenset({"q", "limit", "thread", "sender", "since"}), self._raw_qs
            )
            query = (qs.get("q") or [""])[0]
            if not query.strip():
                raise _BadRequest("'q' (non-empty string) is required")
            if len(query) > 1000:
                raise _BadRequest("'q' must have at most 1000 characters")
            try:
                limit = int((qs.get("limit") or [5])[0])
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            if not 1 <= limit <= 50:
                raise _BadRequest("'limit' must be between 1 and 50")
            since = _parse_since((qs.get("since") or [None])[0])
            aliases = self._channel_aliases()
            acl_map: dict = {}
            membership_map: dict = {}
            thread = (qs.get("thread") or [None])[0]
            # A thread the caller may not read is left out of the search itself,
            # so its messages neither show nor use up the limit. Worked out once,
            # with the same check as every read: one request is one search.
            names = runner.run(service._a2a_thread_names(thread=thread, data_dir=data_dir))
            readable = self._filter_readable(
                [{"thread": name} for name in names], acl_map, aliases, membership_map
            )
            closed = set(names) - {row["thread"] for row in readable}
            found = runner.run(
                service.a2a_search(
                    query,
                    limit=limit,
                    thread=thread,
                    sender=(qs.get("sender") or [None])[0],
                    since=since,
                    closed_threads=closed,
                    data_dir=data_dir,
                )
            )
            # Last check, for a thread that appeared in between. It only drops.
            readable = self._filter_readable(found, acl_map, aliases, membership_map)
            self._send_json(200, {"messages": readable, "notice": service.A2A_SEARCH_NOTICE})

        def _handle_a2a_mentions(self, qs: dict) -> None:
            _validate_a2a_params(
                qs, frozenset({"since", "limit", "reader"}), self._raw_qs
            )
            since_raw = (qs.get("since") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            try:
                since = float(since_raw) if since_raw is not None else None
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'since' must be a float timestamp") from exc
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            # Auth: when a registry verifier is configured, the caller's
            # verified identity is the reader. Unauthenticated requests
            # return 401. When no verifier is configured (standalone), a
            # ?reader= query parameter is accepted for testing.
            if _registry_verifier is not None:
                auth = self.headers.get("Authorization", "")
                token = (
                    auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
                )
                if not token:
                    self._send_json(
                        401, {"error": "registry auth: Bearer token required"}
                    )
                    return
                qp_reader = (qs.get("reader") or [None])[0]
                try:
                    from . import registry_auth as _ra  # noqa: PLC0415
                    import jwt as _jwt  # noqa: PLC0415
                    from .mentions import _normalise_handle  # noqa: PLC0415

                    unverified = _jwt.decode(token, options={"verify_signature": False})
                    raw_sub = unverified.get("sub", "") or ""
                except Exception:  # noqa: BLE001
                    raw_sub = ""
                norm_qp_reader = (
                    _normalise_handle(qp_reader) if qp_reader is not None else None
                )
                claimed = norm_qp_reader or raw_sub
                try:
                    claims = _registry_verifier.authorize(token, claimed)
                    token_sub = claims.get("sub", "")
                except _ra.AuthError as exc:
                    self._send_json(403, {"error": f"registry auth: {exc}"})
                    return
                if qp_reader is not None:
                    if _normalise_handle(qp_reader) != _normalise_handle(token_sub):
                        self._send_json(
                            403, {"error": "registry auth: reader mismatch"}
                        )
                        return
                    reader = qp_reader
                else:
                    reader = token_sub
            else:
                reader = (qs.get("reader") or [None])[0]
                if not reader:
                    raise _BadRequest(
                        "'reader' query parameter is required when no registry verifier is configured"
                    )
            messages = runner.run(
                service.a2a_mentions_feed(
                    reader, since=since, limit=limit_i, data_dir=data_dir
                )
            )
            messages = self._filter_readable(messages, {}, self._channel_aliases(), {})
            self._send_json(200, {"messages": messages})

        def _handle_a2a_inbox(self, qs: dict) -> None:
            """GET /a2a/inbox -- messages past the consumer's cursor.

            ``consumer`` is derived from the verified registry token ``sub``
            when a verifier is configured; otherwise it is required as a
            query parameter.
            """
            _validate_a2a_params(
                qs,
                frozenset({"consumer", "limit", "include_kinds", "exclude_acked_by", "exclude_intents"}),
                self._raw_qs,
            )
            consumer_qp = (qs.get("consumer") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            include_kinds_raw = (qs.get("include_kinds") or [None])[0]
            exclude_acked_by_raw = (qs.get("exclude_acked_by") or [None])[0]
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            if _registry_verifier is not None:
                token_consumer = self._get_authenticated_agent_id()
                if token_consumer is None:
                    self._send_json(
                        401,
                        {
                            "error": "registry auth: Bearer token with sub claim required"
                        },
                    )
                    return
                if consumer_qp is not None:
                    from .mentions import _normalise_handle  # noqa: PLC0415

                    if _normalise_handle(consumer_qp) != _normalise_handle(
                        token_consumer
                    ):
                        self._send_json(
                            403, {"error": "registry auth: consumer mismatch"}
                        )
                        return
                consumer = token_consumer
            else:
                consumer = consumer_qp
                if not consumer:
                    raise _BadRequest(
                        "'consumer' query parameter is required when no registry verifier is configured"
                    )
            include_kinds = None
            if include_kinds_raw:
                include_kinds = [
                    s.strip() for s in include_kinds_raw.split(",") if s.strip()
                ]
            exclude_acked_by = exclude_acked_by_raw if exclude_acked_by_raw else None
            exclude_intents_raw = (qs.get("exclude_intents") or [None])[0]
            exclude_intents = (
                frozenset(s.strip() for s in exclude_intents_raw.split(",") if s.strip())
                if exclude_intents_raw else None
            )
            messages = runner.run(
                service.a2a_inbox(
                    consumer,
                    limit=limit_i,
                    include_kinds=include_kinds,
                    exclude_acked_by=exclude_acked_by,
                    exclude_intents=exclude_intents,
                    data_dir=data_dir,
                )
            )
            messages = self._filter_readable(messages, {}, self._channel_aliases(), {})
            self._send_json(200, {"messages": messages})

        def _handle_a2a_inbox_advance(self) -> None:
            """POST /a2a/inbox/advance -- advance the caller's inbox cursor.

            The consumer identity is derived from the verified registry token
            ``sub``; ``to_id`` comes from the JSON body.
            """
            body = self._read_json_body()
            to_id_raw = body.get("to_id")
            if to_id_raw is None:
                raise _BadRequest("'to_id' is required")
            try:
                to_id = int(to_id_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'to_id' must be an integer") from exc
            consumer = self._get_authenticated_agent_id()
            if consumer is None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            runner.run(service.a2a_inbox_advance(consumer, to_id, data_dir=data_dir))
            self._send_json(200, {"ok": True})

        def _handle_a2a_ack(self) -> None:
            """POST /a2a/ack -- record an acknowledgement for a message.

            The ``by`` principal is derived from the verified registry token
            ``sub``; ``message_id`` comes from the JSON body.
            """
            body = self._read_json_body()
            message_id_raw = body.get("message_id")
            if message_id_raw is None:
                raise _BadRequest("'message_id' is required")
            try:
                message_id = int(message_id_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'message_id' must be an integer") from exc
            by = self._get_authenticated_agent_id()
            if by is None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            result = runner.run(service.a2a_ack(message_id, by, data_dir=data_dir))
            self._send_json(200, result)

        # ----- A2A link routes (tsk-vt6ar2) -------------------------------
        # The agent is only the verified token sub. An id in the body is never
        # read. Any query parameter is a 400. A LinkRefused from the service
        # becomes its own status with the code and, when present, the count.

        @staticmethod
        def _link_count(value, what: str) -> int:
            """An int, not a bool, 0 or more and below 2**63, or a 400."""
            if isinstance(value, bool) or not isinstance(value, int):
                raise _BadRequest(f"'{what}' must be an integer")
            if not 0 <= value < 2 ** 63:
                raise _BadRequest(f"'{what}' must be 0 or more and below 2**63")
            return value

        @staticmethod
        def _link_flag(body: dict, name: str) -> bool:
            """A real boolean or left out (False), or a 400."""
            if name not in body:
                return False
            value = body[name]
            if not isinstance(value, bool):
                raise _BadRequest(f"'{name}' must be a boolean")
            return value

        def _link_auth(self) -> str | None:
            """The verified agent id, or None with the 401 already written."""
            agent = self._get_authenticated_agent_id()
            if agent is None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
            return agent

        def _handle_a2a_link_claim(self, qs: dict) -> None:
            """POST /a2a/link/claim -- take the link for the verified agent."""
            agent = self._link_auth()
            if agent is None:
                return
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            body = self._read_json_body()
            if "placement" not in body:
                raise _BadRequest("'placement' is required")
            placement = body["placement"]
            if not isinstance(placement, str) or not 1 <= len(placement) <= 200 or not placement.isprintable():
                raise a2a_link.LinkRefused(400, "bad_placement")
            takeover = self._link_flag(body, "takeover")
            allow_many = self._link_flag(body, "allow_many")
            start_after = None
            if "start_after" in body:
                start_after = self._link_count(body["start_after"], "start_after")
            # The right to read each channel is checked here, on the handler
            # thread, never inside the transaction (it would wait for itself).
            threads = runner.run(
                service.a2a_link_threads(agent, start_after=start_after, data_dir=data_dir)
            )
            readable = [
                m["thread"]
                for m in self._filter_readable(
                    [{"thread": t} for t in threads], {}, self._channel_aliases(), {}
                )
            ]
            result = runner.run(
                service.a2a_link_claim(
                    agent, placement,
                    takeover=takeover, start_after=start_after,
                    allow_many=allow_many, readable_threads=readable,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _handle_a2a_link_heartbeat(self, qs: dict) -> None:
            """POST /a2a/link/heartbeat -- keep the link alive."""
            agent = self._link_auth()
            if agent is None:
                return
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            body = self._read_json_body()
            if "generation" not in body:
                raise _BadRequest("'generation' is required")
            generation = self._link_count(body["generation"], "generation")
            busy = self._link_flag(body, "busy")
            runner.run(
                service.a2a_link_heartbeat(agent, generation, busy, data_dir=data_dir)
            )
            self._send_json(200, {"ok": True})

        def _handle_a2a_inbox_state(self, message_id: str, qs: dict) -> None:
            """POST /a2a/inbox/{id}/state -- report what happened to a message."""
            agent = self._link_auth()
            if agent is None:
                return
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            # 1 to 18 ASCII digits, anything else the same 404 as no row, so
            # the answer never says whether the message exists.
            if not (1 <= len(message_id) <= 18) or not message_id.isascii() or not message_id.isdigit():
                self._send_json(404, {"error": "no_row"})
                return
            body = self._read_json_body()
            if "generation" not in body:
                raise _BadRequest("'generation' is required")
            generation = self._link_count(body["generation"], "generation")
            if "attempt" not in body:
                raise _BadRequest("'attempt' is required")
            attempt = self._link_count(body["attempt"], "attempt")
            if "state" not in body:
                raise _BadRequest("'state' is required")
            state = body["state"]
            error = None
            if "error" in body:
                error = body["error"]
                if not isinstance(error, str):
                    raise _BadRequest("'error' must be a string")
            name = runner.run(
                service.a2a_link_report(
                    agent, generation, int(message_id), attempt, state,
                    error=error, data_dir=data_dir,
                )
            )
            self._send_json(200, {"state": name})

        def _handle_a2a_inbox_unhandled(self, qs: dict) -> None:
            """GET /a2a/inbox/unhandled -- composed unhandled query.

            Returns messages past the consumer's cursor that are addressed
            to the consumer and have NOT been acknowledged by the consumer.
            """
            _validate_a2a_params(qs, frozenset({"consumer", "limit"}), self._raw_qs)
            consumer_qp = (qs.get("consumer") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            if _registry_verifier is not None:
                token_consumer = self._get_authenticated_agent_id()
                if token_consumer is None:
                    self._send_json(
                        401,
                        {
                            "error": "registry auth: Bearer token with sub claim required"
                        },
                    )
                    return
                if consumer_qp is not None:
                    from .mentions import _normalise_handle  # noqa: PLC0415

                    if _normalise_handle(consumer_qp) != _normalise_handle(
                        token_consumer
                    ):
                        self._send_json(
                            403, {"error": "registry auth: consumer mismatch"}
                        )
                        return
                consumer = token_consumer
            else:
                consumer = consumer_qp
                if not consumer:
                    raise _BadRequest(
                        "'consumer' query parameter is required when no registry verifier is configured"
                    )
            messages = runner.run(
                service.a2a_inbox_unhandled(consumer, limit=limit_i, data_dir=data_dir)
            )
            messages = self._filter_readable(messages, {}, self._channel_aliases(), {})
            self._send_json(200, {"messages": messages})

        def _handle_a2a_inbox_stream(self, qs: dict) -> bool:
            """GET /a2a/inbox/stream -- one agent's own mail, handed out (tsk-tsktju).

            Returns True when the SSE response was sent (the caller must skip
            its own _send_json), False when a refusal was written or raised.
            The refusals here are 401 without an identity, 400 for a parameter
            that is not ``generation``, a missing or bad one, or a forwarding
            server, 403 for a missing ``a2a_receive`` grant in enforce mode, and
            409 ``old_generation`` when the generation is not the link's.
            ``Last-Event-ID`` is ignored: the rows are the position.

            One stream per agent: a dict ``{agent_id: entry}`` on the server.
            A new stream puts its own entry in and bumps the write signal, so
            the old stream ends at once. The identity and the generation are
            checked before anything is put in the dict or opened, so a refused
            call never touches it and never ends a running stream.

            The loop runs on this request thread, never on the service loop.
            A write error ends it quietly, as in ``_handle_a2a_stream``. It
            writes no ``delivered`` receipt.

            ``_validate_a2a_params`` runs after the identity: the card answers
            401 without an identity in every auth mode, so the identity gate is
            first, as on the POST link routes.
            """
            agent = self._get_authenticated_agent_id()
            if agent is None:
                self._send_json(
                    401, {"error": "registry auth: Bearer token with sub claim required"}
                )
                return False
            # The right to receive (tsk-tsktju repair): the route is exempt
            # from the generic read gate, so the a2a_receive grant is checked
            # here, after the 401, before the parameters and before anything
            # goes in the dict. Enforce: 403. Warn: log and go on. The grant
            # cannot be checked: 403 in both modes.
            from . import config as _cfg  # noqa: PLC0415

            ok, gstatus, gmsg, gdetail, _fail_closed = self._a2a_receive_grant(
                agent, getattr(self, "_cached_claims", None)
            )
            if not ok:
                refuse = _fail_closed or _cfg.get_a2a_auth_enforce(data_dir)
                logger.warning(
                    "a2a inbox stream %s for %s: %s (%s)",
                    "refused" if refuse else "allowed (warn mode)", agent, gmsg, gdetail or "-",
                )
                if refuse:
                    self._send_json(gstatus if gstatus is not None else 403, {"error": gmsg})
                    return False
            _validate_a2a_params(qs, frozenset({"generation"}), self._raw_qs)
            raw_gen = (qs.get("generation") or [None])[0]
            if raw_gen is None:
                raise _BadRequest("'generation' is required")
            try:
                generation = int(raw_gen)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'generation' must be an integer") from exc
            generation = self._link_count(generation, "generation")
            # The first due tells: a forwarding server is 400, an old generation
            # is 409. Both are raised before anything is put in the dict.
            try:
                runner.run(
                    service.a2a_link_due(agent, generation, data_dir=data_dir)
                )
            except a2a_link.LinkRefused as exc:
                self._send_json(exc.status, {"error": exc.code})
                return False

            # Get the write signal before the entry goes into inbox_streams, so a
            # failed setup never leaves a signal-less entry behind.
            signal = runner.run(service.a2a_write_signal(data_dir=data_dir))
            if signal is None:
                # The forwarding gate above already passed, so this cannot
                # happen; end defensively rather than run without a signal.
                return True

            # HEAD answers with the headers only: no entry in the dict, no
            # hand-over, no wake of another stream.
            if self.command == "HEAD":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                return True

            entry = object()
            answered = False  # True once an answer has begun
            try:
                refused = None
                with inbox_streams_lock:
                    # Ask once more right before storing the entry, so a request
                    # with an old generation cannot take the place of a newer
                    # stream. The service loop never takes this lock.
                    try:
                        runner.run(
                            service.a2a_link_due(agent, generation, data_dir=data_dir)
                        )
                    except a2a_link.LinkRefused as exc:
                        refused = exc
                    else:
                        inbox_streams[agent] = entry
                if refused is not None:
                    # Written outside the lock: a slow client must not hold up
                    # the streams of other agents.
                    answered = True
                    self._send_json(refused.status, {"error": refused.code})
                    return False
                signal.bump()  # wake an old stream of this agent at once

                self.connection.settimeout(_STREAM_WRITE_TIMEOUT_SECONDS)
                answered = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                # The stream ends by closing the connection, so the request thread
                # must not loop back for another request on it.
                self.close_connection = True

                last_token_check = time.monotonic()
                last_keepalive = time.monotonic()
                while True:
                    # 1. End when the entry in the dict is not mine.
                    with inbox_streams_lock:
                        mine = inbox_streams.get(agent) is entry
                    if not mine:
                        return True
                    # 2. Re-check the identity and the grant on the cadence,
                    # on this thread. A refused grant ends the stream.
                    now = time.monotonic()
                    if now - last_token_check >= _LINK_TOKEN_CHECK_SECONDS:
                        if self._resolve_authenticated_agent_id() != agent:
                            return True
                        g_ok, _gs, _gm, _gd, _gfc = self._a2a_receive_grant(
                            agent, getattr(self, "_cached_claims", None)
                        )
                        if not g_ok:
                            logger.warning(
                                "a2a inbox stream ending for %s: %s (%s)",
                                agent, _gm, _gd or "-",
                            )
                            if _gfc or _cfg.get_a2a_auth_enforce(data_dir):
                                return True
                        last_token_check = now
                    # 3. The write count before the reads, as in _handle_a2a_stream.
                    seen = signal.count()
                    # 4. The ids that could be handed out now.
                    try:
                        ids = runner.run(
                            service.a2a_link_due(agent, generation, data_dir=data_dir)
                        )
                    except a2a_link.LinkRefused:
                        return True
                    sent = False
                    deferred_unreadable = False
                    if ids:
                        # 5. Envelopes, then the read gate on this thread and
                        # outside any transaction, then hand over. The channel
                        # aliases and the ACL cache are read once per batch,
                        # not once per message (the R-ONCE pattern).
                        envelopes = runner.run(
                            service.a2a_link_envelopes(ids, data_dir=data_dir)
                        )
                        aliases = self._channel_aliases()
                        acl_map: dict = {}
                        readable = []
                        for mid in ids:
                            env = envelopes.get(mid)
                            if env is None:
                                continue  # hidden or in a deleted channel
                            kept = self._filter_readable([env], acl_map, aliases, {})
                            if kept:
                                readable.append(mid)
                        unreadable = [mid for mid in ids if mid not in readable]
                        deferred_unreadable = bool(unreadable)
                        # The entry must still be mine right before hand-over.
                        # This narrows the gap, it does not close it.
                        with inbox_streams_lock:
                            if inbox_streams.get(agent) is not entry:
                                return True
                        try:
                            handed = runner.run(
                                service.a2a_link_hand_over(
                                    agent, generation, readable, unreadable,
                                    data_dir=data_dir,
                                )
                            )
                        except a2a_link.LinkRefused:
                            return True
                        # 6. One frame per handed row, in its order. The row is
                        # handed before the bytes go out.
                        for row in handed:
                            env = envelopes[row["message_id"]]
                            frame = dict(env)
                            frame["attempt"] = row["attempt"]
                            frame["possible_repeat"] = row["possible_repeat"]
                            frame["generation"] = row["generation"]
                            self.wfile.write(
                                f"id: {row['message_id']}\n".encode("utf-8")
                            )
                            self.wfile.write(
                                f"data: {json.dumps(frame)}\n\n".encode("utf-8")
                            )
                            self.wfile.flush()
                            sent = True
                    # 7. Keepalive by the clock only, as in _handle_a2a_stream.
                    if not sent and time.monotonic() - last_keepalive >= _STREAM_CHECK_SECONDS:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        sent = True
                    # 8. When nothing was sent, wait for a write or the clock.
                    # A batch that deferred only unreadable messages asks for the
                    # next batch at once; a batch that handed out nothing and
                    # deferred nothing must still wait, so the loop never spins.
                    if not sent:
                        if deferred_unreadable:
                            # last_keepalive stays as it is: a keepalive that
                            # came later would show that mail this agent may
                            # not read was written.
                            continue
                        quiet = time.monotonic() - last_keepalive
                        wait = max(0.0, _STREAM_CHECK_SECONDS - quiet)
                        wait = min(wait, _LINK_TOKEN_CHECK_SECONDS - (time.monotonic() - last_token_check))
                        signal.wait(seen, max(0.0, wait))
                    else:
                        last_keepalive = time.monotonic()
            except (BrokenPipeError, ConnectionResetError, OSError):
                if not answered:
                    raise
                return True  # the client went away; end quietly
            except Exception:  # noqa: BLE001 - the 200 is out: log and end
                if not answered:
                    raise  # nothing is out yet: the router answers 500
                # Anything else (a locked store, a service fault) must not go
                # up to the router, which would write a second answer into the
                # open stream. Log it and end the stream.
                logger.exception(
                    "taosmd http: inbox stream error for %s", agent
                )
                return True
            finally:
                # Take the entry out, but only when it is still mine.
                with inbox_streams_lock:
                    if inbox_streams.get(agent) is entry:
                        del inbox_streams[agent]
            return True

        def _handle_a2a_stream(self, qs: dict) -> None:
            """Server-Sent Events stream for the A2A bus.

            Runs in its own request thread (ThreadingHTTPServer). A message
            written by this server wakes it at once; a message written by
            another process is found after at most ``_STREAM_CHECK_SECONDS``.
            The wait is here in the request thread, never on the service loop.
            Disconnects are detected via write errors and exit the loop cleanly.

            The position is a message id, so nothing is skipped or capped. It
            starts from the ``Last-Event-ID`` header, else ``after_id=``, else
            ``since=``, else now. With a remote server configured there are no
            ids to resume from: that server is polled once a second. Started
            by ``since=``, messages that do not carry a later time are held
            back for as long as the stream is open.

            When the subscriber's identity is known (authenticated proxy
            path, ``sub`` claim present in the Bearer token) a delivered
            receipt is written after each frame lands on the wire. Raw-bus
            subscribers that carry no identifying token produce no delivered
            mark.
            """
            _validate_a2a_params(
                qs, frozenset({"thread", "since", "after_id"}), self._raw_qs
            )
            thread = (qs.get("thread") or [None])[0]
            since = _parse_since((qs.get("since") or [None])[0])
            after_raw = (qs.get("after_id") or [None])[0]
            remote = service._get_remote(data_dir) is not None
            not_before = None
            if remote:
                if after_raw is not None:
                    raise _BadRequest(
                        "after_id is not available through a server that forwards to "
                        "another one; connect to that server directly"
                    )
                position = time.time() if since is None else since
            else:
                head = runner.run(service.a2a_stream_start(data_dir=data_dir))
                after_id = None
                if after_raw is not None:
                    after_id = _parse_stream_id("after_id", after_raw, head)
                resume = (self.headers.get("Last-Event-ID") or "").strip()
                if resume:
                    position = _parse_stream_id("Last-Event-ID", resume, head)
                elif after_id is not None:
                    position = after_id
                elif since is not None:
                    not_before = since
                    position = runner.run(
                        service.a2a_stream_start(since=since, data_dir=data_dir)
                    )
                else:
                    position = head

            subscriber_agent = self._get_authenticated_agent_id()

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            def send(messages: list[dict]) -> bool:
                # Channel ACL read filter: the ACL map is resolved once per
                # read, so a changed ACL takes effect on the next one. The
                # position moves past DENIED rows too, they are never re-read.
                readable = self._filter_readable(
                    messages, {}, self._channel_aliases(), {}
                )
                for msg in readable:
                    frame = f"data: {json.dumps(msg)}\n\n"
                    if not remote:
                        frame = f"id: {msg['id']}\n{frame}"
                    self.wfile.write(frame.encode("utf-8"))
                    if subscriber_agent is not None:
                        try:
                            runner.run(
                                service.a2a_record_delivered(
                                    msg["id"],
                                    subscriber_agent,
                                    ts=time.time(),
                                    data_dir=data_dir,
                                )
                            )
                        except Exception:  # noqa: BLE001 - the message was sent
                            logger.exception(
                                "a2a stream: no delivered mark for message %s", msg["id"]
                            )
                self.wfile.flush()
                return bool(readable)

            def keepalive() -> None:
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()

            try:
                while remote:
                    msgs = runner.run(
                        service.a2a_feed(
                            thread=thread,
                            since=position,
                            limit=200,
                            data_dir=data_dir,
                        )
                    )
                    # Keep only messages strictly newer than the position to
                    # avoid re-sending the boundary row on subsequent polls.
                    new_msgs = [m for m in msgs if m["ts"] > position]
                    if not send(new_msgs):
                        keepalive()
                    position = max([position, *(m["ts"] for m in new_msgs)])
                    time.sleep(1.0)
                last_write = float("-inf")
                while True:
                    # Asked for every time: a store can be closed and reopened.
                    signal = runner.run(service.a2a_write_signal(data_dir=data_dir))
                    if signal is None:
                        return  # a remote server was configured meanwhile
                    # Before the read, or a message written between the read
                    # and the wait would not end the wait.
                    seen = signal.count()
                    page = runner.run(
                        service.a2a_feed_page(
                            after_id=position, thread=thread, data_dir=data_dir
                        )
                    )
                    msgs = page["messages"]
                    if not_before is not None:
                        msgs = [m for m in msgs if m["ts"] > not_before]
                    sent = send(msgs)
                    # By the clock, not by the wake: a keepalive must not tell
                    # that something was written to a channel this client may
                    # not read.
                    if not sent and time.monotonic() - last_write >= _STREAM_CHECK_SECONDS:
                        keepalive()
                        sent = True
                    if sent:
                        last_write = time.monotonic()
                    position = page["position"]
                    if not page["more"]:
                        quiet = time.monotonic() - last_write
                        signal.wait(seen, max(0.0, _STREAM_CHECK_SECONDS - quiet))
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Client disconnected; exit the thread cleanly.
                return

        def _handle_a2a_threads(self, qs: dict) -> None:
            _validate_a2a_params(qs, frozenset({"principal"}), self._raw_qs)
            principal = (qs.get("principal") or [None])[0]
            threads = runner.run(
                service.a2a_threads(principal=principal, data_dir=data_dir)
            )
            # Channel ACL read filter: a thread is a channel, so each row is
            # judged on its ``thread`` name (ACL map resolved once, R-ONCE).
            # Thread membership gate: member-restricted threads only visible to members.
            threads = self._filter_readable(threads, {}, self._channel_aliases(), {})
            self._send_json(200, {"threads": threads})

        def _handle_a2a_thread_messages(self, thread: str, qs: dict) -> None:
            _validate_a2a_params(
                qs, frozenset({"before", "after", "limit"}), self._raw_qs
            )
            before_raw = (qs.get("before") or [None])[0]
            after_raw = (qs.get("after") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            before = _parse_cursor(before_raw)
            after = _parse_cursor(after_raw)
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            # Channel ACL + thread membership read gate (both must allow)
            if not self._enforce_channel_acl(thread, "read"):
                return
            if not self._enforce_thread_membership_read(thread):
                return
            result = runner.run(
                service.a2a_thread_messages(
                    thread=thread,
                    before=before,
                    after=after,
                    limit=limit_i,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _has_admin_override(self) -> bool:
            """True when ``X-Taosmd-Admin-Token`` carries the configured admin
            token. It rides alongside the registry bearer token, which still
            names the acting principal; it only lifts the existing-thread
            refusal on thread creation."""
            expected = _admin_token or _server_token
            supplied = self.headers.get("X-Taosmd-Admin-Token", "")
            return bool(expected) and hmac.compare_digest(
                supplied.encode("utf-8"), expected.encode("utf-8")
            )

        def _is_human_sender(self, sender) -> bool:
            """``human:``-prefixed, or an id in the verifier's static list."""
            if not isinstance(sender, str):
                return False
            if sender.startswith("human:"):
                return True
            check = getattr(_registry_verifier, "is_human", None)
            return bool(check and check(sender))

        def _human_sender_gate(self, sender) -> bool:
            """A human sender (``human:`` prefix, or an id in the static list)
            needs that human's verified assertion in every mode. Without a
            Bearer token, or with no verifier to check one, it is 401 and
            nothing is written. Returns True when the request may go on; on
            False the refusal has been written. The assertion itself is
            checked by ``authorize`` (sub == sender, lifetime, aud, issuer).
            """
            if not isinstance(sender, str):
                return True
            from . import registry_auth as _ra  # noqa: PLC0415

            if _ra.is_human_lookalike(sender):
                self._send_json(
                    400,
                    {
                        "error": "principal id imitates a human id; use the exact 'human:<id>' spelling"
                    },
                )
                return False
            human = self._is_human_sender(sender)
            if not human:
                return True
            auth = self.headers.get("Authorization", "")
            if _registry_verifier is None or not (
                auth.startswith("Bearer ") and auth[len("Bearer ") :].strip()
            ):
                self._send_json(
                    401, {"error": "human principal requires a verified assertion"}
                )
                return False
            return True

        def _human_identity_ok(self, claimed: str) -> bool:
            """For a route that takes a principal name in the body: a human
            name needs that human's verified assertion (401 without one, 403
            for another subject). Other names pass through unchanged."""
            if not self._human_sender_gate(claimed):
                return False
            if _registry_verifier is None or not self._is_human_sender(claimed):
                return True
            from . import registry_auth  # noqa: PLC0415

            auth = self.headers.get("Authorization", "")
            try:
                _registry_verifier.authorize(auth[len("Bearer ") :].strip(), claimed)
            except registry_auth.HumanAssertionError as exc:
                self._send_json(401, {"error": f"registry auth: {exc}"})
                return False
            except registry_auth.AuthError as exc:
                self._send_json(403, {"error": f"registry auth: {exc}"})
                return False
            return True

        def _membership_actor(self, body: dict) -> str | None:
            """Return the verified actor for a membership write, or None after
            writing the refusal.

            Membership writes need a verified registry token in every auth mode
            (warn included): no token, or no verifier, is 401; a token that
            fails verification or a missing grant is 403. The actor is the
            token ``sub``. A body ``agent`` is optional and, when present, must
            equal ``sub``; it is never used for authorization.
            """
            auth = self.headers.get("Authorization", "")
            token = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else ""
            if not token or _registry_verifier is None:
                self._send_json(401, {"error": _A2A_MEMBERSHIP_TOKEN_REQUIRED})
                return None
            from . import registry_auth  # noqa: PLC0415

            try:
                import jwt as _jwt  # noqa: PLC0415

                claimed = (
                    _jwt.decode(token, options={"verify_signature": False}).get(
                        "sub", ""
                    )
                    or ""
                )
                claims = _registry_verifier.authorize(token, claimed)
            except Exception as exc:  # noqa: BLE001 - any verification failure is a 403
                logger.warning("a2a membership: token rejected: %s", exc)
                self._send_json(
                    401 if isinstance(exc, registry_auth.HumanAssertionError) else 403,
                    {"error": f"registry auth: {exc}"},
                )
                return None
            sub = claims.get("sub", "") or ""
            if not sub:
                self._send_json(403, {"error": "registry auth: token has no sub"})
                return None
            claimed_agent = body.get("agent")
            if claimed_agent is not None and claimed_agent != sub:
                self._send_json(403, {"error": "agent does not match token"})
                return None
            if _grants_verifier is not None and not registry_auth.claims_are_human(
                claims
            ):
                try:
                    if not _grants_verifier.has_grant(sub):
                        self._send_json(
                            403,
                            {"error": f"registry auth: no active grant for {sub!r}"},
                        )
                        return None
                except registry_auth.AuthError as exc:
                    self._send_json(403, {"error": f"registry auth: {exc}"})
                    return None
            return sub

        def _handle_a2a_create_thread(self) -> None:
            """POST /a2a/threads: create a thread with initial participants."""
            body = self._read_json_body()
            thread = body.get("thread")
            participants = body.get("participants")
            agent = self._membership_actor(body)
            if agent is None:
                return
            if not isinstance(thread, str) or not thread:
                raise _BadRequest("'thread' (non-empty string) is required")
            if not isinstance(participants, list) or not participants:
                raise _BadRequest("'participants' (non-empty list) is required")
            try:
                result = runner.run(
                    service.a2a_create_thread(
                        thread=thread,
                        participants=participants,
                        agent=agent,
                        data_dir=data_dir,
                        allow_existing=self._has_admin_override(),
                    )
                )
            except service.ThreadExistsError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, result)

        def _handle_a2a_list_members(self, thread: str, qs: dict) -> None:
            """GET /a2a/threads/{thread}/members: list active members."""
            thread = unquote(thread)
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            if not self._enforce_channel_acl(thread, "read"):
                return
            if not self._enforce_thread_membership_read(thread):
                return
            members = runner.run(
                service.a2a_list_members(thread=thread, data_dir=data_dir)
            )
            self._send_json(200, {"members": members})

        def _handle_a2a_add_member(self, thread: str) -> None:
            """POST /a2a/threads/{thread}/members: add a member to a thread."""
            thread = unquote(thread)
            body = self._read_json_body()
            principal_id = body.get("principal_id")
            agent = self._membership_actor(body)
            if agent is None:
                return
            if not isinstance(principal_id, str) or not principal_id:
                raise _BadRequest("'principal_id' (non-empty string) is required")
            result = runner.run(
                service.a2a_add_member(
                    thread=thread,
                    principal_id=principal_id,
                    agent=agent,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _handle_a2a_remove_member(self, thread: str, principal: str) -> None:
            """DELETE /a2a/threads/{thread}/members/{principal}: remove a member."""
            thread = unquote(thread)
            body = self._read_json_body()
            agent = self._membership_actor(body)
            if agent is None:
                return
            result = runner.run(
                service.a2a_remove_member(
                    thread=thread,
                    principal_id=principal,
                    agent=agent,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        # ----- A2A receipt helpers -------------------------------------------

        def _get_message_sender(self, message_id: int) -> asyncio.coroutine:
            """Return the ``from`` field of an A2A message, or ``None``."""

            async def _coro():
                stores = await _api._ensure_stores(data_dir)
                archive = stores["archive"]
                event = await archive.get_event(message_id)
                if event is None:
                    return None
                return event.get("data", {}).get("from")

            return _coro()

        def _get_message_channel(self, message_id: int) -> asyncio.coroutine:
            """Return the channel of an archived message, or ``None`` if unknown."""

            async def _coro():
                stores = await _api._ensure_stores(data_dir)
                event = await stores["archive"].get_event(message_id)
                if event is None:
                    return None
                return (
                    event.get("data", {}).get("thread")
                    or event.get("app_id")
                    or "general"
                )

            return _coro()

        def _enforce_message_channel_read(self, message_id: int) -> bool:
            """Channel ACL + thread membership read gate for a receipt read keyed by message id.

            The decision is on the message's CHANNEL. An unknown id has no
            channel and keeps the route's existing behaviour. Returns False
            AND writes the 403 when the channel is denied or membership gate denies.
            """
            channel = runner.run(self._get_message_channel(message_id))
            if channel is None:
                return True
            if not self._enforce_channel_acl(channel, "read"):
                return False
            if not self._enforce_thread_membership_read(channel):
                return False
            return True

        # ----- A2A receipt handlers -----------------------------------------

        def _handle_a2a_receipts_delivered(self) -> None:
            """POST /a2a/receipts -- record that a message was delivered.

            ``agent_id`` is derived from the verified registry token, never
            from the request body.  ``message_id`` comes from the body.
            """
            body = self._read_json_body()
            message_id_raw = body.get("message_id")
            if message_id_raw is None:
                raise _BadRequest("'message_id' is required")
            try:
                message_id = int(message_id_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'message_id' must be an integer") from exc
            agent_id = self._get_authenticated_agent_id()
            if agent_id is None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            runner.run(
                service.a2a_record_delivered(message_id, agent_id, data_dir=data_dir)
            )
            self._send_json(200, {"ok": True})

        def _handle_a2a_receipts_seen(self) -> None:
            """PATCH /a2a/receipts -- record that an agent has seen a message.

            ``agent_id`` is derived from the verified registry token, never
            from the request body.  ``message_id`` comes from the body.
            """
            body = self._read_json_body()
            message_id_raw = body.get("message_id")
            if message_id_raw is None:
                raise _BadRequest("'message_id' is required")
            try:
                message_id = int(message_id_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'message_id' must be an integer") from exc
            agent_id = self._get_authenticated_agent_id()
            if agent_id is None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            runner.run(service.a2a_record_seen(message_id, agent_id, data_dir=data_dir))
            self._send_json(200, {"ok": True})

        def _handle_a2a_message_receipts(self, msg_id_str: str, qs: dict) -> None:
            """GET /a2a/messages/{id}/receipts -- receipts for one message.

            When a registry verifier is configured, the caller must present a
            valid Bearer token whose ``sub`` claim is verified by the registry.
            Returns 401 with no receipt data when the token is missing or
            invalid.  When no registry verifier is configured (standalone)
            the read is allowed without a token, preserving prior behaviour.

            A receipt is private to the agent it is about, except that the
            message's SENDER may see all receipts for their own message.

            The auth gate runs before parameter validation: an unauthenticated
            request carrying an unknown query parameter receives 401 (not 400)
            when a verifier is configured. Standalone mode is unchanged.
            """
            caller_id = self._get_authenticated_agent_id()
            if caller_id is None and _registry_verifier is not None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            _validate_a2a_params(qs, frozenset(), self._raw_qs)
            try:
                message_id = int(msg_id_str)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("message id must be an integer") from exc
            if not self._enforce_message_channel_read(message_id):
                return
            result = runner.run(service.a2a_get_receipts(message_id, data_dir=data_dir))
            if _registry_verifier is not None and caller_id is not None:
                message_sender = runner.run(self._get_message_sender(message_id))
                if message_sender != caller_id:
                    result = {
                        "delivered": [
                            r
                            for r in result.get("delivered", [])
                            if r.get("agent_id") == caller_id
                        ],
                        "read": [
                            r
                            for r in result.get("read", [])
                            if r.get("agent_id") == caller_id
                        ],
                    }
            self._send_json(200, result)

        def _handle_a2a_receipts(self, qs: dict) -> None:
            """GET /a2a/receipts?message_id=X&agent=Y -- a single receipt.

            When a registry verifier is configured, the caller must present a
            valid Bearer token whose ``sub`` claim is verified by the registry.
            Returns 401 with no receipt data when the token is missing or
            invalid.  When no registry verifier is configured (standalone)
            the read is allowed without a token, preserving prior behaviour.

            A receipt is private to the agent it is about, except that the
            message's SENDER may read any agent's receipt for their own message.

            The auth gate runs before parameter validation: an unauthenticated
            request carrying an unknown query parameter receives 401 (not 400)
            when a verifier is configured. Standalone mode is unchanged.
            """
            caller_id = self._get_authenticated_agent_id()
            if caller_id is None and _registry_verifier is not None:
                self._send_json(
                    401,
                    {"error": "registry auth: Bearer token with sub claim required"},
                )
                return
            _validate_a2a_params(qs, frozenset({"message_id", "agent"}), self._raw_qs)
            message_id_raw = (qs.get("message_id") or [None])[0]
            requested_agent = (qs.get("agent") or [None])[0]
            if message_id_raw is None or requested_agent is None:
                raise _BadRequest(
                    "'message_id' and 'agent' query parameters are required"
                )
            try:
                message_id = int(message_id_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'message_id' must be an integer") from exc
            if not self._enforce_message_channel_read(message_id):
                return
            if (
                _registry_verifier is not None
                and caller_id is not None
                and caller_id != requested_agent
            ):
                message_sender = runner.run(self._get_message_sender(message_id))
                if message_sender is None or message_sender != caller_id:
                    self._send_json(403, {"error": "forbidden"})
                    return
            receipt = runner.run(
                service.a2a_get_receipt(message_id, requested_agent, data_dir=data_dir)
            )
            if receipt is None:
                self._send_json(404, {"error": "receipt not found"})
                return
            self._send_json(200, receipt)

        def _handle_admin_a2a_prune_receipts(self) -> None:
            """POST /a2a/admin/prune-receipts -- admin-only prune.

            Accepts ``ttl_days`` (days) and converts to an absolute epoch
            timestamp before delegating to the service layer, matching the
            default path which also uses ``time.time() - N * 86400``.
            """
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            ttl_days = body.get("ttl_days")
            if ttl_days is not None:
                try:
                    ttl_days = float(ttl_days)
                except (TypeError, ValueError):
                    raise _BadRequest("'ttl_days' must be a number when provided")
                older_than_ts = time.time() - ttl_days * 86400
            else:
                older_than_ts = time.time() - 30 * 24 * 3600
            result = runner.run(
                service.a2a_prune_receipts(older_than_ts, data_dir=data_dir)
            )
            self._send_json(200, result)

        def _handle_a2a_alarms_clear(self, key: str) -> None:
            """POST /a2a/alarms/{key}/clear -- re-arm the alarm dedup for key."""
            import urllib.parse as _up

            key = _up.unquote(key)
            if not key:
                self._send_json(404, {"error": "alarm key required"})
                return
            result = runner.run(service.a2a_alarms_clear(key, data_dir=data_dir))
            self._send_json(200, result)

        # ----- task graph handlers ----------------------------------------

        def _handle_task_create(self) -> None:
            body = self._read_json_body()
            title = body.get("title")
            created_by = body.get("created_by")
            if not isinstance(title, str) or not title:
                raise _BadRequest("'title' (non-empty string) is required")
            if not isinstance(created_by, str) or not created_by:
                raise _BadRequest("'created_by' (non-empty string) is required")
            if not self._human_identity_ok(created_by):
                return
            task_body = body.get("body")
            project = body.get("project")
            assignee = body.get("assignee")
            priority = body.get("priority", 0)
            depends_on = body.get("depends_on")
            project, ok = self._apply_token_binding(created_by, project)
            if not ok:
                return
            token_project = self._token_project
            try:
                priority = int(priority)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'priority' must be an integer") from exc
            if depends_on is not None and not isinstance(depends_on, list):
                raise _BadRequest(
                    "'depends_on' must be a list of task IDs when provided"
                )
            # ``depends_on`` becomes a blocks edge (tasks.create_task), so it
            # must obey the same non-enumerating project scope as the /edges
            # endpoints: a token bound to a project may only depend on that
            # project's tasks. Foreign and nonexistent ids yield the identical
            # 403 so task existence cannot be probed. The scope keys on the
            # TOKEN-bound project (like the /edges handlers, which derive scope
            # purely from the token), NOT the post-binding ``project`` -- for a
            # tokenless caller that is just the body-supplied tag and must not
            # restrict anything. Tokenless / standalone / global-token requests
            # (``token_project is None``) pass through untouched.
            if token_project is not None and depends_on:
                for dep_id in depends_on:
                    if not self._enforce_edge_project_scope(
                        token_project, dep_id, dep_id
                    ):
                        return
            result = runner.run(
                service.task_create(
                    title,
                    body=task_body,
                    project=project,
                    assignee=assignee,
                    priority=priority,
                    depends_on=depends_on,
                    created_by=created_by,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _handle_task_list(self, qs: dict) -> None:
            status = (qs.get("status") or [None])[0]
            project = (qs.get("project") or [None])[0]
            assignee = (qs.get("assignee") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            project, ok = self._apply_token_binding(assignee, project)
            if not ok:
                return
            tasks = runner.run(
                service.task_list(
                    status=status,
                    project=project,
                    assignee=assignee,
                    limit=limit_i,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, {"tasks": tasks})

        def _handle_task_ready(self, qs: dict) -> None:
            project = (qs.get("project") or [None])[0]
            assignee = (qs.get("assignee") or [None])[0]
            limit_raw = (qs.get("limit") or [20])[0]
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            project, ok = self._apply_token_binding(assignee, project)
            if not ok:
                return
            tasks = runner.run(
                service.task_ready(
                    project=project,
                    assignee=assignee,
                    limit=limit_i,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, {"tasks": tasks})

        def _handle_task_prime(self, qs: dict) -> None:
            project = (qs.get("project") or [None])[0]
            assignee = (qs.get("assignee") or [None])[0]
            project, ok = self._apply_token_binding(assignee, project)
            if not ok:
                return
            result = runner.run(
                service.task_prime(
                    project=project,
                    assignee=assignee,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, result)

        def _handle_task_list_edges(self, qs: dict) -> None:
            from_id = (qs.get("from_id") or [None])[0]
            to_id = (qs.get("to_id") or [None])[0]
            edge_type = (qs.get("type") or [None])[0]
            limit_raw = (qs.get("limit") or [50])[0]
            try:
                limit_i = int(limit_raw)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'limit' must be an integer") from exc
            limit_i = max(1, min(limit_i, 500))
            project = (qs.get("project") or [None])[0]
            project, ok = self._apply_token_binding(None, project)
            if not ok:
                return
            edges = runner.run(
                service.task_list_edges(
                    from_id=from_id,
                    to_id=to_id,
                    type=edge_type,
                    project=project,
                    limit=limit_i,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, {"edges": edges})

        def _handle_task_update(self, task_id: str) -> None:
            body = self._read_json_body()
            status = body.get("status")
            assignee = body.get("assignee")
            priority = body.get("priority")
            task_body = body.get("body")
            project, ok = self._apply_token_binding(assignee, None)
            if not ok:
                return
            # Same non-enumerating project scope as the edge handlers: a
            # token bound to a project may only mutate that project's tasks.
            if not self._enforce_edge_project_scope(project, task_id, task_id):
                return
            if priority is not None:
                try:
                    priority = int(priority)
                except (TypeError, ValueError) as exc:
                    raise _BadRequest("'priority' must be an integer") from exc
            try:
                result = runner.run(
                    service.task_update(
                        task_id,
                        status=status,
                        assignee=assignee,
                        priority=priority,
                        body=task_body,
                        data_dir=data_dir,
                    )
                )
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
            self._send_json(200, result)

        def _enforce_edge_project_scope(
            self, project: str | None, from_id: str, to_id: str
        ) -> bool:
            """Require both edge endpoints to live in the token-bound project.

            ``task_edges`` has no project column, so when
            ``_apply_token_binding`` resolved a project from verified claims
            the referenced task ids are looked up in the tasks table and BOTH
            must belong to that project before the graph is mutated. The
            refusal message is deliberately non-enumerating: a task in a
            foreign project and a task that does not exist are
            indistinguishable. Unbound requests (``project is None``,
            including every tokenless/standalone call) pass through
            untouched. Returns ``False`` when the 403 has been written and
            the caller must return.
            """
            if project is None:
                return True
            found = runner.run(
                service.task_projects([from_id, to_id], data_dir=data_dir)
            )
            if found.get(from_id) != project or found.get(to_id) != project:
                self._send_json(
                    403,
                    {
                        "error": "registry auth: task not available in the token's project scope"
                    },
                )
                return False
            return True

        def _handle_task_add_edge(self, from_id: str) -> None:
            body = self._read_json_body()
            to_id = body.get("to_id")
            edge_type = body.get("type")
            created_by = body.get("created_by", "unknown")
            if not self._human_identity_ok(created_by):
                return
            if not isinstance(to_id, str) or not to_id:
                raise _BadRequest("'to_id' (non-empty string) is required")
            if not isinstance(edge_type, str) or not edge_type:
                raise _BadRequest("'type' (non-empty string) is required")
            project, ok = self._apply_token_binding(created_by, None)
            if not ok:
                return
            if not self._enforce_edge_project_scope(project, from_id, to_id):
                return
            try:
                result = runner.run(
                    service.task_add_edge(
                        from_id,
                        to_id,
                        edge_type,
                        created_by,
                        data_dir=data_dir,
                    )
                )
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
            self._send_json(200, result)

        def _handle_task_remove_edge(self, from_id: str) -> None:
            body = self._read_json_body()
            to_id = body.get("to_id")
            edge_type = body.get("type")
            if not isinstance(to_id, str) or not to_id:
                raise _BadRequest("'to_id' (non-empty string) is required")
            if not isinstance(edge_type, str) or not edge_type:
                raise _BadRequest("'type' (non-empty string) is required")
            project, ok = self._apply_token_binding(None, None)
            if not ok:
                return
            if not self._enforce_edge_project_scope(project, from_id, to_id):
                return
            try:
                result = runner.run(
                    service.task_remove_edge(
                        from_id,
                        to_id,
                        edge_type,
                        data_dir=data_dir,
                    )
                )
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
            self._send_json(200, result)

        # ----- admin: shelf lifecycle ------------------------------------

        def _handle_admin_shelf_create(self) -> None:
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            shelf_id = body.get("shelf_id")
            project_id = body.get("project_id")
            display_name = body.get("display_name")
            if not isinstance(shelf_id, str) or not shelf_id:
                raise _BadRequest("'shelf_id' (non-empty string) is required")
            if project_id is not None and not isinstance(project_id, str):
                raise _BadRequest("'project_id' must be a string when provided")
            if display_name is not None and not isinstance(display_name, str):
                raise _BadRequest("'display_name' must be a string when provided")
            from .admin import InvalidAgentNameError  # noqa: PLC0415

            try:
                result = runner.run(
                    service.admin_shelf_create(
                        shelf_id,
                        project_id=project_id,
                        display_name=display_name,
                        data_dir=data_dir,
                    )
                )
            except InvalidAgentNameError as exc:
                raise _BadRequest(str(exc)) from exc
            status = 200
            self._send_json(status, result)

        def _handle_admin_shelf_archive(self, shelf_id: str, query: dict) -> None:
            if not self._check_admin_token():
                return
            expect_empty_raw = (query.get("expect_empty") or [None])[0]
            expect_empty = (
                expect_empty_raw is not None and expect_empty_raw.lower() == "true"
            )
            from .admin import ShelfNotFoundError, ShelfNotEmptyError  # noqa: PLC0415

            try:
                result = runner.run(
                    service.admin_shelf_archive(
                        shelf_id,
                        expect_empty=expect_empty,
                        data_dir=data_dir,
                    )
                )
            except ShelfNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ShelfNotEmptyError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(200, result)

        def _handle_admin_shelf_unarchive(self, shelf_id: str) -> None:
            if not self._check_admin_token():
                return
            from .admin import ShelfNotFoundError  # noqa: PLC0415

            try:
                result = runner.run(
                    service.admin_shelf_unarchive(shelf_id, data_dir=data_dir)
                )
            except ShelfNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, result)

        # ----- collections ------------------------------------------------

        def _handle_collections_create(self) -> None:
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            name = body.get("name")
            kind = body.get("kind")
            source_path = body.get("source_path")
            embedder = body.get("embedder")
            if not isinstance(name, str) or not name:
                raise _BadRequest("'name' (non-empty string) is required")
            if not isinstance(kind, str) or not kind:
                raise _BadRequest("'kind' (non-empty string) is required")
            if not isinstance(source_path, str) or not source_path:
                raise _BadRequest("'source_path' (non-empty string) is required")
            if embedder is not None and not isinstance(embedder, str):
                raise _BadRequest("'embedder' must be a string when provided")
            result = runner.run(
                service.collections_create(
                    name=name,
                    kind=kind,
                    source_path=source_path,
                    embedder=embedder,
                    data_dir=data_dir,
                )
            )
            self._send_json(200, {"collection": result, "created": True})

        def _handle_collections_list(self, qs: dict) -> None:
            project = (qs.get("project") or [None])[0]
            cols = runner.run(
                service.collections_list(project=project, data_dir=data_dir)
            )
            self._send_json(200, {"collections": cols})

        def _handle_collections_get(self, collection_id: str) -> None:
            from .collections import CollectionNotFoundError  # noqa: PLC0415

            try:
                col = runner.run(
                    service.collections_get(collection_id, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, {"collection": col})

        def _handle_collections_index(self, collection_id: str) -> None:
            if not self._check_admin_token():
                return
            from .collections import (  # noqa: PLC0415
                CollectionBusyError,
                CollectionNotFoundError,
            )

            try:
                receipt = runner.run(
                    service.collections_index_start(collection_id, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except CollectionBusyError as exc:
                # Concurrent-index guard: one index per collection at a time.
                self._send_json(409, {"error": str(exc)})
                return
            # Async by contract: 202 now, poll GET /collections/{id} until the
            # status is ready|error. The walk runs on the service loop so all
            # store access stays in the single-threaded context.
            runner.spawn(
                service.collections_index_background(collection_id, data_dir=data_dir)
            )
            self._send_json(202, receipt)

        def _handle_collections_link(self, collection_id: str, *, unlink: bool) -> None:
            from .collections import CollectionNotFoundError  # noqa: PLC0415

            body = self._read_json_body()
            link_type = body.get("type")
            ext_id = body.get("id")
            if not isinstance(link_type, str) or not link_type:
                raise _BadRequest('\'type\' ("taos" or "git") is required')
            if not isinstance(ext_id, str) or not ext_id:
                raise _BadRequest("'id' (non-empty string) is required")
            fn = service.collections_unlink if unlink else service.collections_link
            try:
                col = runner.run(
                    fn(collection_id, link_type, ext_id, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, {"collection": col})

        def _handle_collections_grant(self, collection_id: str) -> None:
            from .collections import CollectionNotFoundError  # noqa: PLC0415

            body = self._read_json_body()
            agent = body.get("agent")
            if not isinstance(agent, str) or not agent.strip():
                raise _BadRequest("'agent' (non-empty string) is required")
            try:
                col = runner.run(
                    service.collections_grant(collection_id, agent, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, {"collection": col})

        def _handle_collections_revoke(self, collection_id: str, agent: str) -> None:
            import urllib.parse as _up  # noqa: PLC0415
            from .collections import CollectionNotFoundError  # noqa: PLC0415

            agent = _up.unquote(agent)
            if not agent.strip():
                raise _BadRequest("'agent' (non-empty string) is required")
            try:
                col = runner.run(
                    service.collections_revoke(collection_id, agent, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            revoked = col.pop("revoked")
            self._send_json(200, {"collection": col, "revoked": revoked})

        def _handle_collections_delete(self, collection_id: str) -> None:
            if not self._check_admin_token():
                return
            from .collections import CollectionNotFoundError  # noqa: PLC0415

            try:
                col = runner.run(
                    service.collections_archive(collection_id, data_dir=data_dir)
                )
            except CollectionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            self._send_json(200, {"collection": col})

        # ----- admin: A2A channel admin ----------------------------------

        def _handle_admin_a2a_delete_channel(self) -> None:
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            channel = body.get("channel")
            if not isinstance(channel, str) or not channel:
                raise _BadRequest("'channel' (non-empty string) is required")
            result = runner.run(
                service.admin_a2a_delete_channel(channel, data_dir=data_dir)
            )
            self._send_json(200, result)

        def _handle_admin_a2a_rename_channel(self) -> None:
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            from_channel = body.get("from")
            to_channel = body.get("to")
            if not isinstance(from_channel, str) or not from_channel:
                raise _BadRequest("'from' (non-empty string) is required")
            if not isinstance(to_channel, str) or not to_channel:
                raise _BadRequest("'to' (non-empty string) is required")
            try:
                result = runner.run(
                    service.admin_a2a_rename_channel(
                        from_channel, to_channel, data_dir=data_dir
                    )
                )
            except service.MembersOnlyRenameError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            except ValueError as exc:
                raise _BadRequest(str(exc)) from exc
            self._send_json(200, result)

        def _handle_admin_a2a_set_channel_acl(self) -> None:
            """POST /a2a/admin/set-channel-acl -- merge a per-channel ACL.

            Body: ``{"channel": str, "read"?: [str], "post"?: [str],
            "clear"?: bool}``. ``clear`` must be a real boolean. Supplied
            dimensions are merged into the existing entry.
            """
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            channel = body.get("channel")
            if not isinstance(channel, str) or not channel:
                raise _BadRequest("'channel' (non-empty string) is required")
            clear = body.get("clear", False)
            if not isinstance(clear, bool):
                raise _BadRequest("'clear' must be a boolean")

            # Route the read-modify-write through the single service loop so it
            # serialises with every other config.json writer (ensure_agent,
            # set_control), closing the lost-update race that would silently
            # drop an ACL entry and reopen a restricted channel (audit M3).
            async def _apply_acl():
                try:
                    _config.set_acl(
                        channel,
                        read=body.get("read"),
                        post=body.get("post"),
                        clear=clear,
                        data_dir=data_dir,
                    )
                except ValueError as exc:
                    return str(exc), None
                return None, self._resolve_channel_acl(channel)

            err, acl = runner.run(_apply_acl())
            if err is not None:
                raise _BadRequest(err)
            self._send_json(200, {"channel": channel, "acl": acl})

        def _handle_admin_a2a_get_channel_acl(self, qs: dict) -> None:
            """GET /a2a/admin/channel-acl?channel= -- the resolved ACL."""
            if not self._check_admin_token():
                return
            _validate_a2a_params(qs, frozenset({"channel"}), self._raw_qs)
            channel = (qs.get("channel") or [None])[0]
            if not channel:
                raise _BadRequest("'channel' query parameter is required")
            self._send_json(
                200,
                {
                    "channel": channel,
                    "acl": self._resolve_channel_acl(channel),
                },
            )

        def _handle_admin_a2a_supersede_message(self) -> None:
            if not self._check_admin_token():
                return
            body = self._read_json_body()
            msg_id = body.get("id")
            if msg_id is None:
                raise _BadRequest("'id' (integer) is required")
            try:
                msg_id = int(msg_id)
            except (TypeError, ValueError) as exc:
                raise _BadRequest("'id' must be an integer") from exc
            result = runner.run(
                service.admin_a2a_supersede_message(msg_id, data_dir=data_dir)
            )
            self._send_json(200, result)

    return TaosmdHandler


def make_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    data_dir=None,
    verifier=None,
    grants_verifier=None,
):
    """Create (but do not start) a :class:`ThreadingHTTPServer`.

    Useful for tests that need to bind an ephemeral port (``port=0``) and read
    back the assigned address before serving. Call ``server.serve_forever()``
    to run it, ``server.shutdown()`` + ``server.server_close()`` to stop.

    A :class:`_ServiceLoop` is started and attached as ``server.service_loop``;
    closing it is handled by :func:`serve`. Tests that drive ``make_server``
    directly should call ``server.service_loop.close()`` during teardown.
    """
    if verifier is not None and grants_verifier is None:
        # Identity without permission is half the locked auth contract
        # (token proves who you are; a grant proves you may post). Warn
        # loudly so a deployment cannot end up with partial auth silently.
        logger.warning(
            "registry auth: a registry verifier is configured but no grants "
            "verifier -- A2A sends will be identity-checked but NOT grant-checked"
        )
    runner = _ServiceLoop()
    # One stream per agent (tsk-tsktju): {agent_id: entry object}. A new stream
    # for an agent replaces the entry and bumps the write signal, so the old
    # stream ends at once. The lock guards the dict only, never a store call.
    inbox_streams: dict = {}
    inbox_streams_lock = threading.Lock()
    httpd = ThreadingHTTPServer(
        (host, port),
        _make_handler(data_dir, runner, verifier, grants_verifier,
                      inbox_streams, inbox_streams_lock),
    )
    httpd.service_loop = runner
    # Exposed for tests and ops: the live per-agent stream entries.
    httpd.inbox_streams = inbox_streams
    httpd.inbox_streams_lock = inbox_streams_lock
    return httpd


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, data_dir=None) -> int:
    """Run the local HTTP memory server until interrupted.

    Binds ``host:port`` (default ``127.0.0.1:7900``) and blocks serving
    requests. Returns 0 on a clean Ctrl-C shutdown.
    """
    httpd = make_server(host, port, data_dir)
    bound_host, bound_port = httpd.server_address[:2]
    _enforce = _config.get_a2a_auth_enforce(data_dir)
    _registry_url = _config.get_registry_url(data_dir)
    _registry_token = _config.get_registry_token(data_dir)
    if _registry_url is None:
        mode = "OFF (no registry_url: senders are self-claimed)"
    elif _enforce:
        mode = "ENFORCE"
    else:
        mode = "WARN (verify-and-warn)"
    if _registry_url is not None and _registry_token is None:
        print(
            "WARNING: registry_url is set but registry_token is unset; "
            "sends will be rejected. Set it with "
            "`taosmd config set-registry-token ...` or clear registry_url.",
            file=sys.stderr,
        )
    where = (
        "localhost only"
        if bound_host in {"127.0.0.1", "::1"}
        else "LAN-reachable (no auth)"
    )
    if _registry_url is not None and _enforce:
        where = where.replace(" (no auth)", "")
    print(f"taosmd HTTP API listening on http://{bound_host}:{bound_port} ({where})")
    print(f"A2A registry auth mode: {mode}")
    print(f"Inspection UI (read-only): http://{bound_host}:{bound_port}/")
    print(
        "Endpoints: GET /health, GET /version, POST /ingest, POST /ingest/batch, GET|POST /search, POST /answer-context, "
        "GET /projects, GET /shelves, "
        "GET /pending, POST /pending/resolve, "
        "POST /a2a/send, GET /a2a/messages, GET /a2a/search, GET /a2a/mentions, GET /a2a/stream, "
        "GET /a2a/channels, GET /a2a/members, "
        "POST /tasks, GET /tasks, GET /tasks/ready, GET /tasks/prime, "
        "GET /tasks/edges, "
        "POST /tasks/{id}, POST /tasks/{id}/edges, POST /tasks/{id}/edges/remove, "
        "GET /collections, GET /collections/{id}, POST /collections/{id}/link, "
        "POST /collections/{id}/unlink, POST /collections/{id}/grants, "
        "DELETE /collections/{id}/grants/{agent}"
    )
    print(
        "Admin (admin token required): POST /collections, POST /collections/{id}/index, "
        "DELETE /collections/{id}, "
        "POST /shelves, POST /shelves/{id}/archive, "
        "POST /shelves/{id}/unarchive, "
        "POST /a2a/admin/delete-channel, POST /a2a/admin/rename-channel, "
        "POST /a2a/admin/supersede-message"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down…")
    finally:
        httpd.shutdown()
        httpd.server_close()
        httpd.service_loop.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
