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
import math
import re
from datetime import datetime, timedelta, timezone

from . import api as _api

#: Shown to the reader model next to the context. Returned verbatim.
GUIDANCE = (
    "Answer from the dated context. You may combine facts and calculate from "
    "the dates (differences, order, how long ago relative to the current "
    "date). Say you don't know only if a fact you need is missing."
)

def default_limit(budget_tokens: int) -> int:
    """Candidate hits for a budget: more room, more candidate sessions."""
    return max(20, budget_tokens // 250)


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


def _extract_content_words(query: str) -> list[str]:
    """Extract content words from a query for archive FTS matching any term.

    Lowercases, splits on word chars, drops single-char tokens and common
    stopwords, de-duplicates.
    """
    stopwords = {
        "a", "an", "the", "and", "or", "but", "if", "because", "as", "until",
        "while", "of", "at", "by", "for", "with", "about", "against", "between",
        "into", "through", "during", "before", "after", "above", "below", "to",
        "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
        "further", "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
        "very", "s", "t", "can", "will", "just", "don", "should", "now",
    }
    tokens = re.findall(r'\w+', query.lower())
    tokens = [t for t in tokens if len(t) > 1 and t not in stopwords]
    return list(dict.fromkeys(tokens))


def _parse_time_expression(question: str, question_date: str | None = None) -> tuple[str | None, str | None]:
    """Try to parse a time expression from the question.

    Returns (window_start, window_end) as YYYY-MM-DD strings, or (None, None)
    if no time expression found. ``question_date`` is used as the reference
    point when no explicit date in the question.
    """
    ref_dt = None
    if question_date:
        ref_dt = _to_datetime(question_date)
        if ref_dt is None:
            ref_dt = datetime.now(timezone.utc)
    else:
        ref_dt = datetime.now(timezone.utc)

    if ref_dt is None:
        return None, None

    q = question.lower()
    # "last month"
    m = re.search(r"last\s+month", q)
    if m:
        first_of_month = ref_dt.replace(day=1)
        last_month = (first_of_month - timedelta(days=1)).replace(day=1)
        next_month = first_of_month
        return last_month.strftime("%Y-%m-%d"), (next_month - timedelta(days=1)).strftime("%Y-%m-%d")

    # "last week" (roughly 7 days)
    m = re.search(r"last\s+week", q)
    if m:
        end = ref_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        start = end - timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    # "last year"
    m = re.search(r"last\s+year", q)
    if m:
        start = ref_dt.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        end = ref_dt.replace(month=12, day=31, hour=23, minute=59, second=0, microsecond=0)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    # "in the last X days"
    m = re.search(r"in the last\s+(\d+)\s+days", q)
    if m:
        n = int(m.group(1))
        end = ref_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        start = end - timedelta(days=n-1)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    # "this month"
    m = re.search(r"this\s+month", q)
    if m:
        first_of_month = ref_dt.replace(day=1)
        return first_of_month.strftime("%Y-%m-%d"), (ref_dt.replace(day=1) + timedelta(days=32)).replace(day=1).strftime("%Y-%m-%d")[:-3]

    # "this week"
    m = re.search(r"this\s+week", q)
    if m:
        start = ref_dt.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=ref_dt.weekday())
        end = start + timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    # "next month"
    m = re.search(r"next\s+month", q)
    if m:
        first_of_next = (ref_dt.replace(day=1) + timedelta(days=32)).replace(day=1)
        return first_of_next.strftime("%Y-%m-%d"), ((first_of_next + timedelta(days=32)).replace(day=1) - timedelta(days=1)).strftime("%Y-%m-%d")

    # "next week"
    m = re.search(r"next\s+week", q)
    if m:
        start = ref_dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=7 - ref_dt.weekday())
        end = start + timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    return None, None


def not_found_message(result: dict) -> str:
    """Build a one-line 'I don't know' message from the result's ``searched`` list.

    Example: 'I could not find this. Searched: memory (40 candidates), archive full text (12 hits), dates 2023-05-01..2023-05-31.'
    """
    parts: list[str] = []
    for entry in result.get("searched", []):
        name = entry.get("source", "memory")
        count = entry.get("candidate_count", 0)
        window = entry.get("date_window")
        window_str = ""
        if window:
            window_str = f", dates {window[0]}..{window[1]}"
        parts.append(f"{name} ({count}{window_str} candidates)")
    if not parts:
        return "I could not find this."
    searched_str = ", ".join(parts)
    return f"I could not find this. Searched: {searched_str}."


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
        self.role = role or "unknown"
        self.text = text
        self.index = index
        self.explicit_dt = explicit_dt  # session_date / timestamp the writer gave
        self.stored_dt = stored_dt  # when the row was stored
        self.session_id = session_id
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
        return f"{self.role}: {self.text}"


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
        head = f"Session {_fmt_date(dt)}" if dt else "Session (date unknown)"
        return "\n".join([head] + [t.line() for t in self.turns])


def _turn_from_row(role, text, meta: dict, created_at, vector_id=None) -> _Turn:
    explicit = _to_datetime(meta.get("session_date")) or _to_datetime(meta.get("timestamp"))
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
    pass_: int = 1,
    prior: dict | None = None,
    question_date: str | None = None,
) -> dict:
    """Build the context an agent answers ``query`` from.

    Retrieval, scoping and access are those of :func:`taosmd.api.search`
    (``agent``, ``project``, ``also_include``, ``mode``, ``collections`` and
    ``collections_only`` mean what they mean there). Rows written before
    sessions were recorded have no turn order, so their hit stands alone.

    Selection is coverage before depth. Candidates are the hits (``limit``,
    default ``max(20, budget_tokens // 250)``), grouped by session and ranked by
    each session's best hit. Pass 1 adds, for every candidate session in rank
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
    "dropped", "searched"}``. ``included`` (in context order) and ``dropped`` (in rank
    order) list one entry per block: ``{"kind", "session_id", "date", "turns": [{"vector_id",
    "archive_id", "session_id", "turn_index"}, ...]}``. An id is ``None`` where it
    is not known (a hit that was not widened carries no vector row id).  ``searched``
    is a list of dicts, one per source tried, with keys ``source``, ``candidate_count``,
    ``date_window`` (if any), ``sessions_considered``, ``included`` and ``dropped``.
    Pass 1 fills ``searched`` from the vector search; pass 2 adds archive full-text
    search entries.
    """
    if not agent:
        raise ValueError("agent name is required")
    if neighbors < 0:
        raise ValueError("neighbors must be >= 0")
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens < 0:
        raise ValueError("budget_tokens must be a non-negative integer")
    if limit is None:
        limit = default_limit(budget_tokens)
    count = tokenizer if tokenizer is not None else estimate_tokens

    if now is None:
        now_dt = datetime.now(timezone.utc)
    else:
        now_dt = _to_datetime(now)
        if now_dt is None:
            raise ValueError(f"cannot read 'now' as a date: {now!r}")

    available = budget_tokens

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
    if not hits:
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

    # A standalone hit whose line is already inside another block adds nothing.
    in_sessions = {t.line() for b in by_session.values() for t in b.turns}
    blocks = [b for b in blocks
              if b in by_session.values() or any(t.line() not in in_sessions for t in b.turns)]

    facts_block = None
    if include_facts and fact_hits:
        facts_block = _Block(len(hits))
        facts_block.kind = "facts"
        facts_block.fixed_text = "\n".join(["Known facts"] + [h.get("text", "") for h in fact_hits])
        blocks.append(facts_block)

    header = f"Current date: {_fmt_date(now_dt)}"

    def fits(candidate: list[_Block]) -> bool:
        return count(_layout(header, candidate, facts_block)) <= available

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

    # A standalone block whose lines all ended up inside a session block (a
    # session grown in pass 2) is a repeat of text already in the context.
    shown = {t.line() for b in chosen if b.full is not None for t in b.turns}
    chosen = [b for b in chosen
              if b.full is not None or b.kind == "facts"
              or any(t.line() not in shown for t in b.turns)]

    if chosen:
        context = _layout(header, chosen, facts_block)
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
    result["searched"] = [
        {
            "source": "memory",
            "candidate_count": limit if limit is not None else default_limit(budget_tokens),
            "date_window": None,
            "sessions_considered": [next((t.session_id for t in b.turns if t.session_id is not None), None) for b in _in_layout_order(chosen, facts_block) if any(t.session_id is not None for t in b.turns)],
            "included": [b["session_id"] for b in result["included"]],
            "dropped": [b["session_id"] for b in result["dropped"]],
        }
    ]
    if pass_ == 2:
        # Pass 2 escalation: enhanced search with archive FTS, time prioritization.
        # Sessions NOT included in prior come first; coverage before depth;
        # whole sessions when they fit; pass-1 sessions only if budget remains;
        # never cut an item.
        prior_sessions: set[str] = set()
        if prior is not None and isinstance(prior, dict):
            if "included" in prior:
                prior_sessions = {b.get("session_id") for b in prior["included"] if b.get("session_id")}

        # 4x the candidate limit for the enhanced search
        pass2_limit = (limit if limit is not None else default_limit(budget_tokens)) * 4

        # Archive full-text search with content words matching any term
        content_words = _extract_content_words(query)
        fts_hits: list[dict] = []
        if content_words:
            from taosmd.archive import _fts_match_query

            fts_query = _fts_match_query(" ".join(content_words))
            if fts_query is not None:
                try:
                    stores = await _api._ensure_stores(data_dir)
                    rows = stores["archive"]._conn.execute(
                        """SELECT a.*, highlight(archive_fts, 1, '<b>', '</b>') as highlight
                           FROM archive_fts f
                           JOIN archive_index a ON a.id = f.rowid
                           WHERE archive_fts MATCH ?
                           ORDER BY bm25(archive_fts)
                           LIMIT ?""",
                        (fts_query, pass2_limit),
                    ).fetchall()
                    fts_hits = [dict(r) for r in rows]
                except Exception:
                    fts_hits = []

        # Parse time expression from question relative to question_date
        time_window_start, time_window_end = _parse_time_expression(query, question_date)

        # Combine vector hits (from pass 1) and FTS hits, deduplicate by text
        all_hits: list[dict] = list(hits)  # start with pass-1 vector hits
        seen_texts: set[str] = set()
        for h in fts_hits:
            t = h.get("text", "")
            if t and t not in seen_texts:
                seen_texts.add(t)
                all_hits.append(h)

        # Group hits by session, respecting prior inclusion status
        fact_hits = [h for h in all_hits if h.get("source") in _FACT_SOURCES]
        turn_hits = [(i, h) for i, h in enumerate(all_hits) if h.get("source") not in _FACT_SOURCES]

        # Determine which sessions are new (not in prior) vs prior-included
        new_session_ids: set[str] = set()
        prior_session_ids: set[str] = set()
        for _, h in turn_hits:
            md = _hit_view(h)[1]
            sid = md.get("session_id")
            if sid is None:
                continue
            if sid in prior_sessions:
                prior_session_ids.add(sid)
            else:
                new_session_ids.add(sid)

        # Build candidate blocks: prioritize new sessions first,
        # then prior-included sessions only if budget remains
        # Re-use the existing block-building but with prioritized session order

        # Re-create the session grouping from all_hits (same as pass 1 wanted logic)
        wanted: set[str] = set()
        for _, h in turn_hits:
            md = _hit_view(h)[1]
            if isinstance(md.get("session_id"), str) and _as_int(md.get("turn_index")) is not None:
                wanted.add(md["session_id"])

        stores = await _api._ensure_stores(data_dir)
        vector_rows = stores["vector"].get_session_rows(wanted, project=project)
        sessions: dict[tuple, list[tuple[int, dict]]] = {}
        for row in vector_rows:
            meta = row["metadata"]
            ti = _as_int(meta.get("turn_index"))
            if ti is None:
                continue
            key = (meta.get("agent"), meta.get("session_id"))
            sessions.setdefault(key, []).append((ti, row))
        for rows in sessions.values():
            rows.sort(key=lambda r: r[0])

        # Prioritize: new sessions first, then prior sessions
        prioritized_session_ids: list[str] = []
        for sid in new_session_ids:
            prioritized_session_ids.append(sid)
        for sid in prior_session_ids:
            if sid not in prioritized_session_ids:
                prioritized_session_ids.append(sid)

        # Build blocks in prioritized order using the same coverage-before-depth logic
        blocks: list[_Block] = []
        by_session: dict[tuple, _Block] = {}
        seen_turns: dict[tuple, set[int]] = {}
        turn_by_index: dict[tuple, dict[int, _Turn]] = {}
        expanded = False

        for sid in prioritized_session_ids:
            # Find the agent for this session
            agent = None
            for key, rows in sessions.items():
                if key[1] == sid:
                    agent = key[0]
                    break
            if agent is None:
                continue
            session_rows = sessions.get((agent, sid)) if agent else []
            if not session_rows:
                continue
            session_rows.sort(key=lambda r: r[0])

            # Build block from session rows
            block = _Block(0)
            window_turns: list[_Turn] = []
            hit_turn: _Turn | None = None
            session_hit_map: dict[int, dict] = {}
            for h in all_hits:
                md = _hit_view(h)[1]
                h_sid = md.get("session_id")
                h_ti = _as_int(md.get("turn_index"))
                if h_sid == sid and h_ti is not None:
                    session_hit_map[h_ti] = h

            for idx, row in session_rows:
                t = _turn_from_row(row["metadata"].get("role"), row["text"], row["metadata"],
                                    row["created_at"], vector_id=row["id"])
                if idx in session_hit_map:
                    if hit_turn is None:
                        hit_turn = t
                window_turns.append(t)
                if idx not in turn_by_index[(agent, sid)]:
                    turn_by_index[(agent, sid)][idx] = t
                if idx not in seen_turns[(agent, sid)]:
                    seen_turns[(agent, sid)].add(idx)
                    block.turns.append(t)
            if hit_turn is None and window_turns:
                hit_turn = window_turns[len(window_turns) // 2]
            block.turns = _in_turn_order(block.turns)
            block.windows = [list(block.turns)]
            block.window_hits = [hit_turn]
            blocks.append(block)

        # Run the same coverage-before-depth pass 1 logic on the prioritized blocks
        ranked = sorted(blocks, key=lambda b: b.rank)
        chosen2: list[_Block] = []
        dropped2: list[_Block] = []
        trimmed2: list[tuple[_Block, list[_Turn]]] = []
        for block in ranked:
            if fits(chosen2 + [block]):
                chosen2.append(block)
                continue
            if block.kind != "session" or not block.windows:
                dropped2.append(block)
                continue
            original = list(block.turns)

            def try_ids(ids: set[int]) -> bool:
                block.turns = _in_turn_order(t for t in original if id(t) in ids)
                return fits(chosen2 + [block])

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
                dropped2.append(block)
                continue
            block.turns = _in_turn_order(t for t in original if id(t) in kept)
            chosen2.append(block)
            trimmed2.append((block, original))

        # Pass 2 depth: grow sessions to whole if budget allows
        if grow:
            for block in chosen2:
                if block.full is None or len(block.full) <= len(block.turns):
                    continue
                window = block.turns
                block.turns, block.whole = block.full, True
                if not fits(chosen2):
                    block.turns, block.whole = window, False

        for block in chosen2:
            if block.full is not None and len(block.full) == len(block.turns):
                block.whole = True

        # Standalone block deduplication
        shown2 = {t.line() for b in chosen2 if b.full is not None for t in b.turns}
        chosen2 = [b for b in chosen2
                   if b.full is not None or b.kind == "facts"
                   or any(t.line() not in shown2 for t in b.turns)]

        if chosen2:
            context2 = _layout(header, chosen2, facts_block)
            result["context"] = context2
            result["tokens_used"] = count(context2)

        # Update sessions_included/trimmed/dropped from pass 2
        result["sessions_included"] = len(chosen2)
        result["sessions_trimmed"] = len(trimmed2)
        # Sessions dropped are prior-included ones that were dropped + new ones that didn't fit
        # Plus the original pass-1 drops
        result["sessions_dropped"] = len(dropped2) + len(dropped)  # combine prioritized drops with original
        result["expanded"] = expanded or True  # pass 2 expands

        # Rebuild included/dropped lists for pass 2
        result["included"] = [b.ids(count) for b in _in_layout_order(chosen2, facts_block)]
        result["dropped"] = [b.ids(count) for b in sorted(dropped2 + leftovers, key=lambda b: b.rank)]

        # Add archive FTS entry to searched
        if time_window_start is not None or time_window_end is not None:
            result["searched"].append({
                "source": "archive_fts",
                "candidate_count": len(fts_hits),
                "date_window": (time_window_start, time_window_end) if time_window_start and time_window_end else None,
                "sessions_considered": list(new_session_ids | prior_session_ids),
                "included": [b["session_id"] for b in result["included"] if b.get("session_id") in new_session_ids],
                "dropped": [b["session_id"] for b in result["dropped"] if b.get("session_id") in prior_session_ids],
            })
        else:
            result["searched"].append({
                "source": "archive_fts",
                "candidate_count": len(fts_hits),
                "date_window": None,
                "sessions_considered": list(new_session_ids | prior_session_ids),
                "included": [b["session_id"] for b in result["included"]],
                "dropped": [b["session_id"] for b in result["dropped"]],
            })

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
