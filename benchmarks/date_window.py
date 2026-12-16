"""Opt-in date-window retrieval lever for E-061 (hs-date-1 / text2date).

This is strictly benchmark-side.  Nothing here is called by the shipped
retrieval path, so defaults are unchanged.

Wraps ``text2date.parse(query, anchor=...) -> list[tuple[date, date]]``
(through the :mod:`taosmd.temporal` resolver, default ``"regex"``) and applies
either a soft score boost (Arm 1) or a candidate union (Arm 2) to hits
carrying ``session_date`` metadata.  Empty resolved ranges mean pure
passthrough.

Flags (E-061):
    --date-window-mode off|soft|union     default off
    --date-boost                          bounded +w added to rrf_score (or
                                          similarity when rrf_score is absent)
    --date-pad-days                       edge tolerance around each window
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from statistics import quantiles
from typing import Callable

from taosmd.answer_context import _to_datetime
from taosmd.temporal import RESOLVERS, Resolver, resolve_query_window


def _as_now(anchor: date | datetime | None) -> datetime:
    if anchor is None:
        return datetime.now()
    if isinstance(anchor, datetime):
        return anchor
    return datetime(anchor.year, anchor.month, anchor.day)


def parse_ranges(
    query: str,
    anchor: date | datetime | None = None,
    resolver: str | Resolver = "regex",
) -> list[tuple[date, date]]:
    """Resolve ``query`` into a list of inclusive (start, end) date ranges.

    Uses the temporal resolver (default ``"regex"``).  Returns ``[]`` when no
    window resolves, which callers treat as pure passthrough.
    """
    window = resolve_query_window(query, _as_now(anchor), resolver=resolver)
    if window is None:
        return []
    start, end = window
    return [(start.date(), end.date())]


def _session_date(hit: dict, date_key: str = "session_date") -> date | None:
    """Best-effort parse of a hit's session_date as a date.

    Reuses taosmd.answer_context._to_datetime.  Checks the nested user
    metadata layer first (LoCoMo session dates live there), then the outer
    metadata dict.  Never raises.
    """
    meta = hit.get("metadata", {}) or {}
    inner = meta.get("metadata") if isinstance(meta, dict) else None
    candidates = [inner, meta] if isinstance(inner, dict) else [meta]
    for cand in candidates:
        raw = cand.get(date_key)
        if raw is None:
            continue
        dt = _to_datetime(raw)
        if dt is not None:
            return dt.date()
    return None


def _hit_id(hit: dict) -> tuple:
    """Deduplication key: (session_id, turn_index)."""
    meta = hit.get("metadata", {}) or {}
    inner = meta.get("metadata") if isinstance(meta, dict) else None
    cand = inner if isinstance(inner, dict) else meta
    sid = cand.get("session_id") or cand.get("session")
    ti = cand.get("turn_index")
    return (sid, ti)


def _in_window(d: date, start: date, end: date, pad_days: int) -> bool:
    pad = timedelta(days=pad_days)
    return (start - pad) <= d <= (end + pad)


def apply_soft_boost(
    hits: list[dict],
    ranges: list[tuple[date, date]],
    pad_days: int = 1,
    boost: float = 0.25,
    date_key: str = "session_date",
) -> list[dict]:
    """Arm 1 (soft): bounded boost +w to rrf_score (or similarity) for in-window hits.

    Undated and out-of-window hits are untouched and never hard-dropped.
    Returns a new list, re-sorted by the boosted score.
    """
    if not ranges:
        return list(hits)
    modified = list(hits)
    factor = 1.0 + float(boost)
    for hit in modified:
        d = _session_date(hit, date_key)
        if d is None:
            continue
        if any(_in_window(d, s, e, pad_days) for s, e in ranges):
            if "rrf_score" in hit:
                hit["rrf_score"] = hit["rrf_score"] * factor
            elif "score" in hit:
                hit["score"] = hit["score"] * factor
    modified.sort(key=lambda h: h.get("rrf_score", h.get("score", 0.0)), reverse=True)
    return modified


def apply_union(
    hits: list[dict],
    ranges: list[tuple[date, date]],
    pad_days: int = 1,
    candidate_top_k: int | None = None,
    fetch_in_range: Callable[[date, date, int], list[dict]] | None = None,
    date_key: str = "session_date",
) -> list[dict]:
    """Arm 2 (union): union in-range candidates into the pool before Arm 1's boost.

    For each resolved range, calls ``fetch_in_range(start, end, limit)`` (when
    provided) to surface turns/sessions whose ``session_date`` falls inside the
    range, capped at ``candidate_top_k`` per range.  Results are unioned into
    the candidate pool, deduplicated by ``(session_id, turn_index)``.

    Does not apply the soft boost itself; call apply_soft_boost afterwards.
    Empty ranges return the input pool unchanged.
    """
    if not ranges:
        return list(hits)
    pooled = list(hits)
    seen: set[tuple] = {_hit_id(h) for h in pooled}
    for start, end in ranges:
        extras = fetch_in_range(start, end, candidate_top_k) if fetch_in_range else []
        if candidate_top_k is not None:
            extras = extras[:candidate_top_k]
        for hit in extras:
            key = _hit_id(hit)
            if key in seen:
                continue
            seen.add(key)
            pooled.append(hit)
    return pooled


# ---------------------------------------------------------------------------
# Metrics: any- / all-evidence Recall@5 and mean evidence fraction
# ---------------------------------------------------------------------------


def _top5_sessions(row: dict) -> set:
    retrieved = row.get("retrieved_sessions") or []
    return set(retrieved[:5])


def any_evidence_r5(rows: list[dict]) -> tuple[int, float]:
    """Share of non-_abs rows with at least one evidence session in top 5.

    Returns (N, any_r5).  Rows with empty evidence (``_abs``) are excluded
    from the denominator and N is reported explicitly.
    """
    usable = [r for r in rows if (r.get("evidence_sessions") or [])]
    n = len(usable)
    if n == 0:
        return 0, 0.0
    hits = sum(1 for r in usable if _top5_sessions(r) & set(r["evidence_sessions"]))
    return n, hits / n


def all_evidence_r5(rows: list[dict]) -> tuple[int, float]:
    """Share of non-_abs rows with ALL evidence sessions in top 5.

    Returns (N, all_r5).
    """
    usable = [r for r in rows if (r.get("evidence_sessions") or [])]
    n = len(usable)
    if n == 0:
        return 0, 0.0
    hits = sum(1 for r in usable if set(r["evidence_sessions"]) <= _top5_sessions(r))
    return n, hits / n


def mean_evidence_fraction(rows: list[dict]) -> tuple[int, float]:
    """Mean of |evidence intersect top5| / |evidence| over non-_abs rows.

    Returns (N, mean_frac).
    """
    usable = [r for r in rows if (r.get("evidence_sessions") or [])]
    n = len(usable)
    if n == 0:
        return 0, 0.0
    total = 0.0
    for r in usable:
        evidence = set(r["evidence_sessions"])
        total += len(_top5_sessions(r) & evidence) / len(evidence)
    return n, total / n


# ---------------------------------------------------------------------------
# Parser report: per-query window, invented-date rate, latency p50/p95
# ---------------------------------------------------------------------------


def _ranges_equal(a: list[tuple[date, date]], b: list[tuple[date, date]]) -> bool:
    if len(a) != len(b):
        return False
    return sorted(a) == sorted(b)


def parser_report(rows: list[dict]) -> dict:
    """Score a parser over a supplied query list.

    Each row: {query, is_temporal, expected_ranges, resolved_ranges, parse_ms}.
    Reports exact-match accuracy on temporal queries, invented-date rate on
    non-temporal queries (resolved non-empty when gold is empty), and parse
    latency p50/p95.
    """
    temporal = [r for r in rows if r.get("is_temporal")]
    nontemporal = [r for r in rows if not r.get("is_temporal")]

    n_temp = len(temporal)
    exact = (
        sum(1 for r in temporal if _ranges_equal(r.get("resolved_ranges", []), r.get("expected_ranges", [])))
        / n_temp
        if n_temp
        else 0.0
    )

    n_nontemp = len(nontemporal)
    invented = (
        sum(1 for r in nontemporal if r.get("resolved_ranges"))
        / n_nontemp
        if n_nontemp
        else 0.0
    )

    latencies = sorted(float(r.get("parse_ms", 0.0)) for r in rows)
    p50 = quantiles(latencies, n=2, method="inclusive")[0] if latencies else 0.0
    p95 = quantiles(latencies, n=20, method="inclusive")[-1] if latencies else 0.0

    return {
        "temporal_queries": n_temp,
        "exact_match_accuracy": round(exact, 4),
        "non_temporal_queries": n_nontemp,
        "invented_date_rate": round(invented, 4),
        "parse_latency_p50_ms": round(p50, 4),
        "parse_latency_p95_ms": round(p95, 4),
    }


__all__ = [
    "parse_ranges",
    "apply_soft_boost",
    "apply_union",
    "any_evidence_r5",
    "all_evidence_r5",
    "mean_evidence_fraction",
    "parser_report",
    "RESOLVERS",
    "Resolver",
]
