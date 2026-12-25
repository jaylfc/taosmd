"""Answer-ready context: dated session blocks, oldest first, inside a token budget.

``search`` returns raw ranked hits. This module turns those hits into the one
string an agent answers from:

* hits come from :func:`taosmd.api.search` itself, so owner, agent, project and
  collection-grant scoping and the fusion are the ones search applies;
* each conversation-turn hit is widened to its neighbouring turns of the same
  session, in their original order;
* turns are grouped into one block per session, each headed by the session's
  own date, and the blocks are laid out oldest first;
* blocks are added in the rank order of their best hit while they fit the token
  budget. A block that does not fit is dropped whole and the next one is tried;
  nothing is ever cut in the middle.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

from . import api as _api

logger = logging.getLogger(__name__)

#: Shown to the reader model next to the context. Returned verbatim.
GUIDANCE = (
    "Answer from the dated context. You may combine facts and calculate from "
    "the dates (differences, order, how long ago relative to the current "
    "date). Say you don't know only if a fact you need is missing."
)

MAX_LIMIT = 500
MAX_BUDGET_TOKENS = 262144
_FIELD_MAX_LEN = 200
_SUMMARY_HEADER = "Summaries of earlier sessions (written by a model, the turns below count more)"


def _sanitise_field(value: str | None) -> tuple[str | None, bool]:
    """Replace control chars with space and cap at _FIELD_MAX_LEN.

    Returns (sanitised, changed). None/empty passes through unchanged.
    """
    if not isinstance(value, str) or not value:
        return value, False
    sanitised = "".join(
        " " if (ord(c) < 32 or ord(c) == 127 or 128 <= ord(c) <= 159) else c
        for c in value
    )
    if len(sanitised) > _FIELD_MAX_LEN:
        sanitised = sanitised[:_FIELD_MAX_LEN]
    return sanitised, sanitised != value


def _identifier_malformed(value: str) -> bool:
    """True when an identifier must be left out instead of stored: it carries
    control characters or exceeds the field cap.

    Identifiers are never rewritten or shortened at ingest (display may
    shorten them); a malformed one is simply omitted and the field name is
    recorded in _sanitised_fields, as other malformed values are.
    """
    return len(value) > _FIELD_MAX_LEN or any(
        ord(c) < 32 or ord(c) == 127 or 128 <= ord(c) <= 159 for c in value)


def _render_text(value: str) -> str:
    """Neutralise control and bidirectional characters in text shown to the
    reader (role lines and session headings).

    Stored values are untouched; only what is rendered changes. Control
    characters below 32, 127 and C1 (128-159, which includes U+0085), the
    line and paragraph separators U+2028/U+2029, and the bidirectional
    controls U+202A-U+202E and U+2066-U+2069 become spaces, so a stored
    value can never forge a heading or spoof a role at render time.
    """
    return "".join(
        " "
        if (ord(c) < 32 or ord(c) == 127 or 128 <= ord(c) <= 159
            or c in "\u2028\u2029" or "\u202a" <= c <= "\u202e"
            or "\u2066" <= c <= "\u2069")
        else c
        for c in value
    )


def default_limit(budget_tokens: int) -> int:
    """Candidate hits for a budget: more room, more candidate sessions.

    The default is clamped to MAX_LIMIT so a large budget never yields a
    default limit the caller would have to reject; an explicit limit the
    caller gave is still validated against MAX_LIMIT.
    """
    return min(max(20, budget_tokens // 250), MAX_LIMIT)


_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_DATE_FORMATS = (
    "%Y/%m/%d (%a) %H:%M",  # LongMemEval haystack dates
    "%Y/%m/%d (%a)",
    "%Y-%m-%d (%a)",
    "%Y/%m/%d %H:%M",
    "%Y/%m/%d",
    "%Y-%m-%d",
)
_FACT_SOURCES = ("kg", "kg_expansion")


#: The phrases that mark an "I don't know" style answer (the LongMemEval
#: runner's list, lower case).
_ABSTENTION_PHRASES = (
    "i don't know",
    "i do not know",
    "i'm sorry",
    "not in the context",
    "does not contain",
    "no information",
)


def is_abstention(text: str) -> bool:
    """True when ``text`` reads as a decline to answer ("I don't know" and kin).

    Case-insensitive substring match on :data:`_ABSTENTION_PHRASES`; a curly
    apostrophe counts as a straight one. An empty or non-string value is not an
    abstention (it is a missing answer).
    """
    if not isinstance(text, str) or not text.strip():
        return False
    folded = text.lower().replace("\u2019", "'")
    return any(p in folded for p in _ABSTENTION_PHRASES)


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: characters / 3.5, rounded up."""
    return math.ceil(len(text) / 3.5)


def default_budget_tokens(
    window_tokens: int,
    used_tokens: int = 0,
    answer_reserve: int = 512,
    reasoning_reserve: int = 0,
    share: float = 0.4,
) -> int:
    """Context budget for one turn, from the model window and what is already used.

    ``min(int(window * share), window - used - answer_reserve -
    reasoning_reserve)``, floored at 0. This is the only place the reserves
    live: the result is the *evidence budget* to pass to :func:`answer_context`
    as ``budget_tokens``, which does not subtract anything further.

    ``share`` caps evidence at 40% of the window. ``used_tokens`` (system
    prompt, tools and conversation at turn start; about 22k for a typical
    agent) is subtracted first. At a 32,768-token window that leaves about 10k
    tokens of evidence for a non-reasoning reader (``default_budget_tokens(32768,
    used_tokens=22000)`` is 10256).
    """
    return max(
        0,
        min(
            int(window_tokens * share),
            window_tokens - used_tokens - answer_reserve - reasoning_reserve,
        ),
    )


def _to_datetime(value) -> datetime | None:
    """Best-effort parse of an epoch, ISO string or LongMemEval date, as UTC."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                return _to_datetime(float(text))
            except ValueError:
                return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return None


def _fmt_date(dt: datetime) -> str:
    dt = dt.astimezone(timezone.utc)
    return f"{dt.strftime('%Y-%m-%d')} ({_DAYS[dt.weekday()]})"


def _as_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


class _Turn:
    __slots__ = ("role", "text", "index", "explicit_dt", "stored_dt",
                 "session_id", "vector_id", "archive_id")

    def __init__(self, role, text, index, explicit_dt, stored_dt,
                 session_id=None, vector_id=None, archive_id=None):
        self.role = role if isinstance(role, str) and role else "unknown"
        self.text = text
        self.index = index
        if isinstance(explicit_dt, str):
            explicit_dt = _to_datetime(explicit_dt)
        self.explicit_dt = explicit_dt  # session_date / timestamp the writer gave
        self.stored_dt = stored_dt  # when the row was stored
        self.session_id = session_id if isinstance(session_id, str) else None
        self.vector_id = vector_id  # vector row id, when known
        self.archive_id = archive_id  # archive line id, when known

    def ids(self) -> dict:
        return {
            "vector_id": self.vector_id,
            "archive_id": self.archive_id,
            "session_id": self.session_id,
            "turn_index": self.index,
        }

    def line(self) -> str:
        return f"{_render_text(self.role)}: {self.text}"


class _Block:
    kind = "session"

    def __init__(self, rank: int):
        self.rank = rank
        self.turns: list[_Turn] = []
        self.full: list[_Turn] | None = None  # every turn of the session, if known
        self.whole = False  # True once ``turns`` is the whole session
        self.fixed_text: str | None = None  # a block rendered by hand (facts)
        self.windows: list[list[_Turn]] = []  # hit windows, best hit first
        self.window_hits: list[_Turn | None] = []  # the hit turn of each window

    def date(self) -> datetime | None:
        explicit = [t.explicit_dt for t in self.turns if t.explicit_dt is not None]
        if explicit:
            return min(explicit)
        stored = [t.stored_dt for t in self.turns if t.stored_dt is not None]
        return min(stored) if stored else None

    def ids(self, count) -> dict:
        """The items in this block, for the ``included`` / ``dropped`` report."""
        dt = self.date()
        sid = next((t.session_id for t in self.turns if t.session_id is not None), None)
        return {
            "kind": self.kind,
            "session_id": sid,
            "date": _fmt_date(dt) if dt else None,
            "span": "whole" if self.whole else "window",
            "tokens": count(self.render()),
            "turns": [t.ids() for t in self.turns],
        }

    def render(self) -> str:
        if self.fixed_text is not None:
            return self.fixed_text
        dt = self.date()
        head = f"Session {_render_text(_fmt_date(dt))}" if dt else "Session (date unknown)"
        return "\n".join([head] + [t.line() for t in self.turns])


def _turn_from_row(role, text, meta: dict, created_at, vector_id=None) -> _Turn:
    sdate = meta.get("session_date")
    if isinstance(sdate, str):
        sdate, _ = _sanitise_field(sdate)
    explicit = _to_datetime(sdate) or _to_datetime(meta.get("timestamp"))
    archive_id = meta.get("archive_span_id")
    sid = meta.get("session_id")
    return _Turn(
        role=meta.get("role"),
        text=text,
        index=_as_int(meta.get("turn_index")),
        explicit_dt=explicit,
        stored_dt=_to_datetime(created_at),
        session_id=sid if isinstance(sid, str) else None,
        vector_id=vector_id,
        archive_id=archive_id if isinstance(archive_id, int) else None,
    )


def _hit_view(hit: dict) -> tuple[str, dict]:
    """A hit's verbatim text and the metadata the layout reads.

    A vector hit already carries both. An archive hit holds an 80 character
    summary as its text and the verbatim turn (with its role and session
    fields) in ``data_json``, and names its agent ``agent_name``; both are
    lifted here so it takes part in session grouping like any other turn.
    """
    md = hit.get("metadata") or {}
    text = hit.get("text", "")
    if hit.get("source") != "archive":
        return text, md
    view: dict = {"agent": md.get("agent_name"), "archive_span_id": md.get("id")}
    try:
        data = json.loads(md.get("data_json") or "")
    except (TypeError, ValueError):
        data = None
    if isinstance(data, dict):
        text = str(data.get("content", text))
        view["role"] = data.get("role")
        view["timestamp"] = data.get("timestamp")
        view.update(_api._session_meta(data))
    return text, {k: v for k, v in view.items() if v is not None}


def _turn_from_hit(hit: dict) -> _Turn:
    text, md = _hit_view(hit)
    return _turn_from_row(md.get("role"), text, md, hit.get("timestamp"))


def _summary_date(value) -> str:
    dt = _to_datetime(value)
    if dt is None:
        return "date unknown"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return _fmt_date(dt)


def _render_oneline(value) -> str:
    """Render stored text as a single safe line (no line breaks, no control chars)."""
    if not isinstance(value, str):
        value = "" if value is None else str(value)
    return " ".join(_render_text(value).split())


def _summaries_block(crystals: list[dict]) -> _Block:
    lines = [_SUMMARY_HEADER]
    for c in crystals:
        sid = _render_oneline(c.get("session_id"))
        narrative = _render_oneline(c.get("narrative"))
        date = _summary_date(c.get("session_start"))
        lines.append(f"<{date}> [session {sid}]: {narrative}")
    b = _Block(-1)
    b.kind = "summaries"
    b.fixed_text = "\n".join(lines)
    return b


async def _load_answer_summaries(query, *, agent, project, also_include, collections,
                                 collections_only, data_dir) -> tuple[list[dict], bool]:
    """Return (rows, enabled). enabled is True only when the setting is on."""
    if project or collections_only:
        # setting may be on; but spec says no summaries when project/collections_only.
        # Still need to know if setting is on? "only present when the setting is on".
        from taosmd import config as _config  # noqa: PLC0415
        enabled = bool(_config.get_controls(data_dir).get("answer_summaries", False))
        return [], enabled
    from taosmd import config as _config  # noqa: PLC0415
    controls = _config.get_controls(data_dir)
    if not controls.get("answer_summaries", False):
        return [], False
    db_path = Path(_api._resolve_data_dir(data_dir)) / "crystals.db"
    if not db_path.exists():
        return [], True
    search_agents = _api._resolve_search_agents(
        agent, project, also_include, collections, collections_only, data_dir)
    if search_agents is None:
        return [], True
    from .crystallize import CrystalStore  # noqa: PLC0415
    cs = CrystalStore(db_path=db_path)
    try:
        await cs.init()
        rows = await cs.search_words(query, limit=5, agents=search_agents)
    finally:
        await cs.close()
    out = []
    for row in rows:
        narrative = row.get("narrative")
        if not isinstance(narrative, str) or not narrative.strip():
            continue
        out.append(row)
    return out, True


@_api._holds_stores
async def answer_context(
    query: str,
    *,
    agent: str,
    data_dir=None,
    budget_tokens: int,
    now=None,
    neighbors: int = 2,
    limit: int | None = None,
    tokenizer=None,
    include_facts: bool = False,
    project: str | None = None,
    also_include: list[str] | None = None,
    mode: str | None = None,
    collections: list[str] | None = None,
    collections_only: bool = False,
    grow: bool = True,
) -> dict:
    """Build the context an agent answers ``query`` from.

    Retrieval, scoping and access are those of :func:`taosmd.api.search`
    (``agent``, ``project``, ``also_include``, ``mode``, ``collections`` and
    ``collections_only`` mean what they mean there). Rows written before
    sessions were recorded have no turn order, so their hit stands alone.

    Selection is coverage before depth. Candidates are the hits (``limit``,
    default ``max(20, budget_tokens // 250)`` clamped to MAX_LIMIT), grouped by
    session and ranked by each session's best hit. Pass 1 adds, for every candidate session in rank
    order, its hit turns plus ``neighbors`` turns either side, if that fits.
    Pass 2 then goes through the included sessions again in rank order and
    grows each to the whole session (every turn, original order) when the whole
    session fits in what is left. A session that does not fit whole keeps its
    window. ``grow=False`` skips pass 2.

    Layout, one string: ``Current date: <YYYY-MM-DD (Ddd)>``, a blank line, then
    one block per session, oldest first, blocks separated by one blank line.
    Each block is ``Session <YYYY-MM-DD (Ddd)>`` (or ``Session (date unknown)``)
    followed by one ``role: text`` line per turn in original order.

    Budget, in tokens: ``budget_tokens`` is the evidence budget, the tokens the
    returned ``context`` string may take, headers included. Nothing is
    subtracted from it here (the answer and reasoning reserves belong to
    :func:`default_budget_tokens`), so ``budget_available == budget_tokens``.
    Library calls impose no upper bound on ``budget_tokens``; the HTTP and MCP
    servers cap it at 1,000,000.
    ``tokenizer`` (``str -> int``) counts when given, else ``ceil(chars / 3.5)``.
    ``tokens_used`` is the count of the returned context and never exceeds
    ``budget_tokens``. When no block fits the context is the empty string.

    ``limit`` is the number of hits fetched.
    ``include_facts`` appends knowledge-graph fact hits as a final ``Known
    facts`` block; they are off by default.

    A session whose block does not fit whole is trimmed, not dropped: its hit
    windows are added best hit first and each one that fits is kept (the bare
    hit turn if even the best window does not fit). Counts: ``sessions_included``
    is the sessions with at least one turn in the context, ``sessions_trimmed``
    the included ones that lost some turns to the budget, ``sessions_dropped``
    the sessions with no turn in the context; ``sessions_included +
    sessions_dropped`` is the number of candidate sessions. ``dropped`` names
    every candidate turn left out (a trimmed session appears there with just its
    lost turns).

    Returns ``{"context", "guidance", "sessions_included", "sessions_trimmed",
    "sessions_dropped", "hits_total", "tokens_used", "budget_available", "expanded", "included",
    "dropped"}``. ``included`` (in context order) and ``dropped`` (in rank order)
    list one entry per block: ``{"kind", "session_id", "date", "turns": [{"vector_id",
    "archive_id", "session_id", "turn_index"}, ...]}``. An id is ``None`` where it
    is not known (a hit that was not widened carries no vector row id).
    """
    if not agent:
        raise ValueError("agent name is required")
    if neighbors < 0:
        raise ValueError("neighbors must be >= 0")
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens < 0:
        raise ValueError("budget_tokens must be a non-negative integer")
    if limit is None:
        limit = default_limit(budget_tokens)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if limit > MAX_LIMIT:
        raise ValueError(f"limit must be <= {MAX_LIMIT}")
    count = tokenizer if tokenizer is not None else estimate_tokens

    if now is None:
        now_dt = datetime.now(timezone.utc)
    else:
        now_dt = _to_datetime(now)
        if now_dt is None:
            raise ValueError(f"cannot read 'now' as a date: {now!r}")

    available = budget_tokens
    # Once, so that search and the session read below use the same stores.
    data_dir = _api._resolve_data_dir(data_dir)

    summaries: list[dict] = []
    summaries_enabled = False
    try:
        summaries, summaries_enabled = await _load_answer_summaries(
            query,
            agent=agent,
            project=project,
            also_include=also_include,
            collections=collections,
            collections_only=collections_only,
            data_dir=data_dir,
        )
    except Exception:
        logger.warning("answer_context: failed to load session summaries", exc_info=True)
        from taosmd import config as _config  # noqa: PLC0415
        summaries_enabled = bool(_config.get_controls(data_dir).get("answer_summaries", False))
        summaries = []

    hits = await _api.search(
        query,
        agent=agent,
        project=project,
        also_include=also_include,
        limit=limit,
        mode=mode,
        collections=collections,
        collections_only=collections_only,
        min_candidates=limit,
        data_dir=data_dir,
    )

    result = {
        "context": "",
        "guidance": GUIDANCE,
        "sessions_included": 0,
        "sessions_trimmed": 0,
        "sessions_dropped": 0,
        "hits_total": len(hits),
        "tokens_used": 0,
        "budget_available": available,
        "expanded": False,
        "included": [],
        "dropped": [],
    }
    if summaries_enabled:
        result["summaries_included"] = []
    if not hits and not summaries:
        return result

    fact_hits = [h for h in hits if h.get("source") in _FACT_SOURCES]
    turn_hits = [(i, h) for i, h in enumerate(hits) if h.get("source") not in _FACT_SOURCES]

    # Neighbours come through the vector store's own scoped loader (same project,
    # TTL and supersede rules as recall). They are grouped by (agent, session),
    # and only the agents that produced a hit are ever read, so a neighbour is
    # never from an agent search did not let the caller read.
    wanted: set[str] = set()
    for _, h in turn_hits:
        md = _hit_view(h)[1]
        if isinstance(md.get("session_id"), str) and _as_int(md.get("turn_index")) is not None:
            wanted.add(md["session_id"])
    sessions: dict[tuple, list[tuple[int, dict]]] = {}
    if wanted:
        stores = await _api._ensure_stores(data_dir)
        for row in stores["vector"].get_session_rows(wanted, project=project):
            meta = row["metadata"]
            ti = _as_int(meta.get("turn_index"))
            if ti is None:
                continue
            sessions.setdefault((meta.get("agent"), meta.get("session_id")), []).append((ti, row))
        for rows in sessions.values():
            rows.sort(key=lambda r: r[0])

    blocks: list[_Block] = []
    by_session: dict[tuple, _Block] = {}
    seen_turns: dict[tuple, set[int]] = {}
    turn_by_index: dict[tuple, dict[int, _Turn]] = {}
    expanded = False
    for rank, hit in turn_hits:
        md = _hit_view(hit)[1]
        sid, ti = md.get("session_id"), _as_int(md.get("turn_index"))
        rows = sessions.get((md.get("agent"), sid)) if ti is not None else None
        pos = next((p for p, (idx, _) in enumerate(rows or []) if idx == ti), None)
        if pos is None:
            block = _Block(rank)
            block.turns.append(_turn_from_hit(hit))
            block.windows = [list(block.turns)]
            block.window_hits = [block.turns[0] if block.turns else None]
            blocks.append(block)
            continue
        key = (md.get("agent"), sid)
        block = by_session.get(key)
        if block is None:
            block = by_session[key] = _Block(rank)
            seen_turns[key] = set()
            turn_by_index[key] = {}
            block.windows = []
            block.window_hits = []
            blocks.append(block)
            block.full = [
                _turn_from_row(r["metadata"].get("role"), r["text"], r["metadata"],
                               r["created_at"], vector_id=r["id"])
                for _, r in rows
            ]
        block.rank = min(block.rank, rank)
        window_turns: list[_Turn] = []
        hit_turn: _Turn | None = None
        for idx, row in rows[max(0, pos - neighbors): pos + neighbors + 1]:
            if idx not in turn_by_index[key]:
                turn_by_index[key][idx] = _turn_from_row(
                    row["metadata"].get("role"), row["text"], row["metadata"], row["created_at"],
                    vector_id=row["id"])
            t = turn_by_index[key][idx]
            window_turns.append(t)
            if idx == ti and hit_turn is None:
                hit_turn = t
            if idx not in seen_turns[key]:
                seen_turns[key].add(idx)
                block.turns.append(t)
        if hit_turn is None and window_turns:
            hit_turn = window_turns[len(window_turns) // 2]
        block.windows.append(window_turns)
        block.window_hits.append(hit_turn)
        block.turns.sort(key=lambda t: t.index if t.index is not None else 0)
        expanded = expanded or neighbors > 0

    # A standalone hit whose line is already inside another block is kept for
    # now: the containing session block may be dropped for budget later (issue 3),
    # in which case the standalone hit must survive. Dedup happens after selection.
    in_sessions = {t.line() for b in by_session.values() for t in b.turns}
    shadowed_standalone: list[_Block] = []
    filtered_blocks: list[_Block] = []
    for b in blocks:
        if b in by_session.values() or any(t.line() not in in_sessions for t in b.turns):
            filtered_blocks.append(b)
        else:
            shadowed_standalone.append(b)
    blocks = filtered_blocks

    facts_block = None
    if include_facts and fact_hits:
        facts_block = _Block(len(hits))
        facts_block.kind = "facts"
        facts_block.fixed_text = "\n".join(["Known facts"] + [h.get("text", "") for h in fact_hits])
        blocks.append(facts_block)

    header = f"Current date: {_fmt_date(now_dt)}"

    summaries_block = None
    summaries_selected: list[dict] = []
    if summaries:
        summary_budget = max(0, available // 4)
        picked: list[dict] = []
        for row in summaries:
            candidate_rows = picked + [row]
            b = _summaries_block(candidate_rows)
            if count(b.render()) <= summary_budget:
                picked = candidate_rows
            # one that does not fit is left out, never cut
        if picked:
            summaries_block = _summaries_block(picked)
            summaries_selected = picked

    def layout_blocks(session_blocks: list[_Block]) -> list[_Block]:
        ordered = []
        if summaries_block is not None:
            ordered.append(summaries_block)
        ordered.extend(_in_layout_order(session_blocks, facts_block))
        return ordered

    def layout_text(session_blocks: list[_Block]) -> str:
        return "\n\n".join([header] + [b.render() for b in layout_blocks(session_blocks)])

    def fits(candidate: list[_Block]) -> bool:
        return count(layout_text(candidate)) <= available

    # Pass 1, coverage: every candidate session gets its window before any
    # session is grown. A session block that does not fit whole is trimmed: its
    # hit windows are added one at a time, best hit first, and each window that
    # fits is kept. If even the best hit's window does not fit, the bare hit
    # turn is tried; the session is dropped only when that does not fit either.
    # Sessions are still visited in rank order, so a trimmed session never
    # displaces an earlier one.
    ranked = sorted(blocks, key=lambda b: b.rank)
    chosen: list[_Block] = []
    dropped: list[_Block] = []  # sessions with no turn in the context
    trimmed: list[tuple[_Block, list[_Turn]]] = []  # (block, every candidate turn)
    for block in ranked:
        if fits(chosen + [block]):
            chosen.append(block)
            continue
        if block.kind != "session" or not block.windows:
            dropped.append(block)
            continue
        original = list(block.turns)

        def try_ids(ids: set[int]) -> bool:
            block.turns = _in_turn_order(t for t in original if id(t) in ids)
            return fits(chosen + [block])

        kept: set[int] = set()
        for wi, window in enumerate(block.windows):
            add = {id(t) for t in window} - kept
            if add and try_ids(kept | add):
                kept |= add
                continue
            if wi == 0:
                hit = block.window_hits[0]
                if hit is not None and try_ids({id(hit)}):
                    kept = {id(hit)}
                    continue
                kept = set()
                break
        if not kept:
            block.turns = original
            dropped.append(block)
            continue
        block.turns = _in_turn_order(t for t in original if id(t) in kept)
        chosen.append(block)
        trimmed.append((block, original))

    # Pass 2, depth: with what is left, grow sessions to the whole session in
    # rank order. A session that does not fit whole keeps its window.
    if grow:
        for block in chosen:
            if block.full is None or len(block.full) <= len(block.turns):
                continue
            window = block.turns
            block.turns, block.whole = block.full, True
            if not fits(chosen):
                block.turns, block.whole = window, False

    for block in chosen:
        if block.full is not None and len(block.full) == len(block.turns):
            block.whole = True

    # Restore standalone hits that were shadowed only by session blocks that
    # ended up dropped for budget (issue 3): dedup by block, not by rendered
    # line. A shadowed standalone hit is a distinct hit, so it is kept out of
    # the context only when it does not fit the budget -- never merely because
    # another chosen block happens to render the same line (that block may
    # itself have been dropped for budget, or the line deserves to appear under
    # its own hit). ``chosen`` is the record of the blocks actually chosen.
    if shadowed_standalone:
        for block in shadowed_standalone:
            if fits(chosen + [block]):
                chosen.append(block)
            else:
                dropped.append(block)

    # A standalone block whose lines all ended up inside a session block (a
    # session grown in pass 2) is a repeat of text already in the context.
    shown = {t.line() for b in chosen if b.full is not None for t in b.turns}
    chosen = [b for b in chosen
              if b.full is not None or b.kind == "facts"
              or any(t.line() not in shown for t in b.turns)]

    if chosen or summaries_block is not None:
        context = layout_text(chosen)
        if count(context) > available and summaries_block is not None and not chosen:
            context = ""
            summaries_block = None
            summaries_selected = []
        if context:
            result["context"] = context
            result["tokens_used"] = count(context)
    # What the budget cost the sessions that were included: the candidate turns
    # that are not in the context (checked after pass 2, which may have grown a
    # session back to whole).
    leftovers: list[_Block] = []
    for block, original in trimmed:
        have = {id(t) for t in block.turns}
        lost = [t for t in original if id(t) not in have]
        if lost:
            part = _Block(block.rank)
            part.turns = _in_turn_order(lost)
            leftovers.append(part)

    result["sessions_included"] = len(chosen)
    result["sessions_trimmed"] = len(leftovers)
    result["sessions_dropped"] = len(dropped)
    result["expanded"] = expanded
    result["included"] = [b.ids(count) for b in _in_layout_order(chosen, facts_block)]
    result["dropped"] = [b.ids(count) for b in sorted(dropped + leftovers, key=lambda b: b.rank)]
    if summaries_enabled:
        result["summaries_included"] = [
            {
                "id": row.get("id"),
                "session_id": row.get("session_id"),
                "agent": row.get("agent_name"),
                "date": _summary_date(row.get("session_start")),
            }
            for row in summaries_selected
        ]
    return result


def _in_turn_order(turns) -> list[_Turn]:
    return sorted(turns, key=lambda t: (t.index is None, t.index if t.index is not None else 0))


def _in_layout_order(chosen, facts_block):
    """Session blocks oldest first (undated first), the facts block last."""
    def key(block):
        dt = block.date()
        return (dt is not None, dt or datetime.min.replace(tzinfo=timezone.utc), block.rank)

    sessions = sorted((b for b in chosen if b is not facts_block), key=key)
    return sessions + [b for b in chosen if b is facts_block]


def _layout(header: str, chosen, facts_block) -> str:
    return "\n\n".join([header] + [b.render() for b in _in_layout_order(chosen, facts_block)])
