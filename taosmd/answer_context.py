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

Two passes are available. Pass 1 (the default) is exactly the behaviour above.
Pass 2 is used when the reader abstains on the pass-1 result: within the same
budget it re-searches with a 4x candidate limit, adds archive full-text search
hits over every record the caller may read (same scoping as search), ranks
sessions inside a parsed time window first, and includes whole sessions that
fit without cutting any item -- sessions not seen in pass 1 come first, so
evidence pass 1 ranked out of the budget can still be found. Results gain a
``searched`` list (one entry per source tried: source, candidate count, date
window if any, sessions considered/included/dropped), and
:func:`not_found_message` builds the final one-line "I don't know" reply from
it.
"""

from __future__ import annotations

import calendar
import json
import math
import re
from datetime import datetime, timezone

from . import api as _api
from .archive import _FTS_STOPWORDS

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


def _content_words(query: str) -> str:
    """The question's content words, de-duplicated and stopword-free, for archive
    full-text search. Falls back to the raw words when nothing remains."""
    terms = re.findall(r"\w+", query.lower())
    filtered = [t for t in terms if len(t) > 1 and t not in _FTS_STOPWORDS]
    if not filtered:
        filtered = terms
    seen: set[str] = set()
    words: list[str] = []
    for term in filtered:
        if term not in seen:
            seen.add(term)
            words.append(term)
    return " ".join(words)


def _date_window_for(query: str, question_date, now_dt) -> tuple[str, str] | None:
    """Parse a time expression in ``query`` relative to ``question_date`` (or now)
    into an inclusive ``[start, end]`` month window, or ``None`` when there is
    no time expression to parse."""
    try:
        import dateparser  # noqa: PLC0415
    except ImportError:
        return None
    base = _to_datetime(question_date) if question_date is not None else now_dt
    found = dateparser.parse(
        query, settings={"RELATIVE_BASE": base, "RETURN_AS_TIMEZONE_AWARE": True}
    )
    if found is None:
        return None
    day = found.astimezone(timezone.utc)
    last = calendar.monthrange(day.year, day.month)[1]
    start = day.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = day.replace(day=last, hour=23, minute=59, second=59, microsecond=0)
    return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))


def _archive_hit(row: dict) -> dict:
    """Reshape an archive full-text row into a search-style hit."""
    return {
        "text": row.get("summary", ""),
        "source": "archive",
        "timestamp": row.get("timestamp"),
        "confidence": 0.0,
        "metadata": row,
    }


def _archive_row_readable(row: dict, search_agents: list[str] | None, project) -> bool:
    """Same scoping as search: only agents the caller may read, and the project
    when one is set."""
    if search_agents is None or row.get("agent_name") not in search_agents:
        return False
    if project is not None and row.get("project") != project:
        return False
    return True


def _block_session_id(block: _Block) -> str | None:
    return next((t.session_id for t in block.turns if t.session_id is not None), None)


def _session_dicts(sids: list[str], block_dates: dict[str, str | None]) -> list[dict]:
    return [{"session_id": sid, "date": block_dates.get(sid)} for sid in sids]


def _hit_session_ids(hits: list[dict]) -> list[str]:
    seen: set[str] = set()
    sids: list[str] = []
    for h in hits:
        md = _hit_view(h)[1]
        sid = md.get("session_id")
        if isinstance(sid, str) and sid not in seen:
            seen.add(sid)
            sids.append(sid)
    return sids


def not_found_message(result: dict) -> str:
    """One-line "I don't know" reply built from a result's ``searched`` entries.

    Example: ``I could not find this. Searched: memory (40 candidates), archive
    full text (12 hits), dates 2023-05-01..2023-05-31.``
    """
    parts: list[str] = []
    for entry in result.get("searched") or []:
        source = entry.get("source", "source")
        candidates = entry.get("candidates", 0)
        if source == "memory":
            parts.append(f"memory ({candidates} candidates)")
        elif source == "archive":
            parts.append(f"archive full text ({candidates} hits)")
        else:
            parts.append(f"{source} ({candidates})")
    for entry in result.get("searched") or []:
        window = entry.get("date_window")
        if window:
            parts.append(f"dates {window[0]}..{window[1]}")
            break
    return "I could not find this. Searched: " + ", ".join(parts) + "."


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
    question_date=None,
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

    Two passes are available. Pass 1 (the default) is exactly the behaviour
    described above. Pass 2 is used when the reader abstains on the pass-1
    result, which the caller passes back as ``prior``: inside the same budget it
    re-searches with a 4x candidate limit, adds archive full-text search hits
    over every record the caller may read (same scoping as search), ranks
    sessions inside a parsed time window first when the question contains a
    time expression (anchored at ``question_date`` or now), and includes whole
    sessions that fit without cutting any item -- sessions not seen in pass 1
    come first, so evidence pass 1 ranked out of the budget can still be found.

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
    "dropped", "searched"}``. ``included`` (in context order) and ``dropped`` (in rank order)
    list one entry per block: ``{"kind", "session_id", "date", "turns": [{"vector_id",
    "archive_id", "session_id", "turn_index"}, ...]}``. An id is ``None`` where it
    is not known (a hit that was not widened carries no vector row id). ``searched`` lists
    one dict per source tried: ``source``, ``candidates``, ``date_window`` when a time
    expression was parsed, and ``sessions_considered`` / ``sessions_included`` /
    ``sessions_dropped``.
    """
    if not agent:
        raise ValueError("agent name is required")
    if pass_ not in (1, 2):
        raise ValueError("pass_ must be 1 or 2")
    if pass_ == 2 and not isinstance(prior, dict):
        raise ValueError("pass 2 requires the pass-1 result as prior")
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
    if question_date is not None:
        question_dt = _to_datetime(question_date)
        if question_dt is None:
            raise ValueError(f"cannot read 'question_date' as a date: {question_date!r}")
    else:
        question_dt = None

    available = budget_tokens
    date_window = _date_window_for(query, question_dt, now_dt) if pass_ == 2 else None

    # Pass 2 re-searches with a 4x candidate limit inside the same budget.
    search_limit = 4 * limit if pass_ == 2 else limit

    memory_hits = await _api.search(
        query,
        agent=agent,
        project=project,
        also_include=also_include,
        limit=search_limit,
        mode=mode,
        collections=collections,
        collections_only=collections_only,
        min_candidates=search_limit,
        data_dir=data_dir,
    )

    fts_hits: list[dict] = []
    search_agents = None
    stores = None
    if pass_ == 2:
        search_agents = _api._resolve_search_agents(
            agent, project, also_include, collections, collections_only, data_dir,
        )
        if search_agents is not None:
            words = _content_words(query)
            if words:
                stores = await _api._ensure_stores(data_dir)
                rows = await stores["archive"].search_fts(words, limit=search_limit)
                fts_hits = [
                    _archive_hit(row)
                    for row in rows
                    if _archive_row_readable(row, search_agents, project)
                ]

    hits = memory_hits + fts_hits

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
        if pass_ == 1:
            result["searched"] = [{
                "source": "memory", "candidates": 0, "date_window": None,
                "sessions_considered": [], "sessions_included": [], "sessions_dropped": [],
            }]
        else:
            empty = {"sessions_considered": [], "sessions_included": [], "sessions_dropped": []}
            result["searched"] = [
                {"source": "memory", "candidates": 0, "date_window": date_window, **empty},
                {"source": "archive", "candidates": 0, "date_window": date_window, **empty},
            ]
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
        if stores is None:
            stores = await _api._ensure_stores(data_dir)
        if pass_ == 2:
            # Same scoping code as search: agent namespaces and project.
            rows = stores["vector"].get_session_rows(
                wanted, project=project, search_agents=search_agents
            )
        else:
            rows = stores["vector"].get_session_rows(wanted, project=project)
        for row in rows:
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

    block_dates: dict[str, str | None] = {}
    for b in blocks:
        sid = _block_session_id(b)
        if sid is not None and sid not in block_dates:
            dt = b.date()
            block_dates[sid] = _fmt_date(dt) if dt else None

    facts_block = None
    if include_facts and fact_hits:
        facts_block = _Block(len(hits))
        facts_block.kind = "facts"
        facts_block.fixed_text = "\n".join(["Known facts"] + [h.get("text", "") for h in fact_hits])
        blocks.append(facts_block)

    header = f"Current date: {_fmt_date(now_dt)}"

    def fits(candidate: list[_Block]) -> bool:
        return count(_layout(header, candidate, facts_block)) <= available

    chosen: list[_Block] = []
    dropped: list[_Block] = []  # sessions with no turn in the context
    trimmed: list[tuple[_Block, list[_Turn]]] = []  # (block, every candidate turn)

    if pass_ == 1:
        # Pass 1, coverage: every candidate session gets its window before any
        # session is grown. A session block that does not fit whole is trimmed: its
        # hit windows are added one at a time, best hit first, and each window that
        # fits is kept. If even the best hit's window does not fit, the bare hit
        # turn is tried; the session is dropped only when that does not fit either.
        # Sessions are still visited in rank order, so a trimmed session never
        # displaces an earlier one.
        ranked = sorted(blocks, key=lambda b: b.rank)
        chosen = []
        dropped = []
        trimmed = []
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

    else:
        # Pass 2, re-search after an abstention: same budget, 4x the candidate
        # limit plus archive full-text hits. Sessions not seen in pass 1 come
        # first, whole sessions are included when they fit, nothing is cut.
        prior_sessions = {
            b.get("session_id")
            for b in (prior or {}).get("included") or []
            if isinstance(b, dict) and b.get("session_id")
        }

        def order_key(block: _Block) -> tuple:
            sid = _block_session_id(block)
            dt = block.date()
            in_window = (
                date_window is not None
                and dt is not None
                and date_window[0] <= dt.astimezone(timezone.utc).date().isoformat()
                <= date_window[1]
            )
            return (sid in prior_sessions, not in_window, block.rank)

        for block in sorted(blocks, key=order_key):
            turns = block.full if block.full is not None else block.turns
            trial = _Block(block.rank)
            trial.turns = _in_turn_order(turns)
            if fits(chosen + [trial]):
                chosen.append(trial)
            else:
                dropped.append(block)

        if facts_block is not None and fits(chosen + [facts_block]):
            chosen.append(facts_block)

        # A standalone block whose lines all ended up inside a chosen whole
        # session is a repeat of text already in the context.
        shown = {t.line() for b in chosen if b.full is not None for t in b.turns}
        chosen = [b for b in chosen
                  if b.full is not None or any(t.line() not in shown for t in b.turns)]

        expanded = False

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
    if pass_ == 1:
        result["sessions_trimmed"] = len(leftovers)
        result["expanded"] = expanded
        result["dropped"] = [b.ids(count) for b in sorted(dropped + leftovers, key=lambda b: b.rank)]
    else:
        result["sessions_trimmed"] = 0
        result["dropped"] = [b.ids(count) for b in sorted(dropped, key=lambda b: b.rank)]
    result["sessions_dropped"] = len(dropped)
    result["included"] = [b.ids(count) for b in _in_layout_order(chosen, facts_block)]

    if pass_ == 1:
        considered_sids: list[str] = []
        for b in blocks:
            sid = _block_session_id(b)
            if sid is not None and sid not in considered_sids:
                considered_sids.append(sid)
        chosen_ids = {_block_session_id(b) for b in chosen if _block_session_id(b) is not None}
        result["searched"] = [
            {
                "source": "memory",
                "candidates": len(memory_hits),
                "date_window": None,
                "sessions_considered": _session_dicts(considered_sids, block_dates),
                "sessions_included": [s for s in _session_dicts(considered_sids, block_dates)
                                      if s["session_id"] in chosen_ids],
                "sessions_dropped": [s for s in _session_dicts(considered_sids, block_dates)
                                     if s["session_id"] not in chosen_ids],
            }
        ]
    else:
        chosen_ids = {_block_session_id(b) for b in chosen if _block_session_id(b) is not None}
        mem_sids = _hit_session_ids(memory_hits)
        fts_sids = _hit_session_ids(fts_hits)

        def _entry(source: str, sids: list[str], candidates: int) -> dict:
            considered = _session_dicts(sids, block_dates)
            wanted = set(sids) & chosen_ids
            return {
                "source": source,
                "candidates": candidates,
                "date_window": date_window,
                "sessions_considered": considered,
                "sessions_included": [s for s in considered if s["session_id"] in wanted],
                "sessions_dropped": [s for s in considered if s["session_id"] not in wanted],
            }

        result["searched"] = [
            _entry("memory", mem_sids, len(memory_hits)),
            _entry("archive", fts_sids, len(fts_hits)),
        ]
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
