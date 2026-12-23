"""Claim lookup reads the claims table once for all ids, not per id."""
import asyncio
import json
import random

from taosmd import api as a
from taosmd.claims.store import ClaimStore, VALID_STATUSES

_ORDER = {s: i for i, s in enumerate(
    ("supported", "unverified", "partial", "contradicted", "unsupported"))}


def _store(tmp_path):
    s = ClaimStore(db_path=str(tmp_path / "claims.db"))
    asyncio.run(s.init())
    return s


def _claim(cs, spans, status):
    cid = asyncio.run(cs.add_claim("fact " + str(spans), list(spans),
                                   source_extractor="regex"))
    asyncio.run(cs.set_status(cid, status, verifier_model="m", now=1.0))
    return cid


def _reference_statuses(cs, all_ids):
    """Read every claim and decode, worst wins (the old behaviour)."""
    out = {}
    for span in all_ids:
        statuses = [
            row["status"]
            for row in cs._conn.execute("SELECT archive_span_ids, status FROM claims")
            if span in json.loads(row["archive_span_ids"])
        ]
        if statuses:
            out[span] = max(statuses, key=lambda s: _ORDER[s])
    return out


def test_statuses_match_reference_on_random_claims(tmp_path):
    cs = _store(tmp_path)
    rng = random.Random(7)
    statuses = list(VALID_STATUSES)
    for i in range(200):
        spans = [rng.randint(1, 60) for _ in range(rng.randint(1, 4))]
        # every status is used, round-robin so the fixture covers all of them
        _claim(cs, spans, statuses[i % len(statuses)])

    all_ids = list(range(1, 61))
    got = asyncio.run(cs.statuses_for_spans(all_ids))
    assert got == _reference_statuses(cs, all_ids)
    for span in all_ids:
        if span not in _reference_statuses(cs, all_ids):
            assert span not in got
        assert asyncio.run(cs.status_for_spans([span])) == got.get(span)
    assert asyncio.run(cs.status_for_spans([])) is None


def test_empty_list_runs_no_query(tmp_path):
    cs = _store(tmp_path)
    _claim(cs, [1, 2], "supported")
    seen = []
    cs._conn.set_trace_callback(seen.append)
    assert asyncio.run(cs.statuses_for_spans([])) == {}
    assert not [q for q in seen if q.lstrip().upper().startswith("SELECT")]


def test_one_query_for_all_hits(tmp_path):
    cs = _store(tmp_path)
    for span in range(1, 11):
        _claim(cs, [span], "supported")
    hits = [
        {"text": f"h{i}", "confidence": 0.5, "metadata": {"archive_span_id": i}}
        for i in range(1, 11)
    ]
    seen = []
    cs._conn.set_trace_callback(seen.append)
    asyncio.run(a._attach_and_gate_claims(hits, cs, "prefer_verified"))
    selects = [q for q in seen if q.lstrip().upper().startswith("SELECT")]
    assert len(selects) == 1, selects
    assert "claims" in selects[0].lower()


def test_claimed_span_ids_with_ids(tmp_path):
    cs = _store(tmp_path)
    _claim(cs, [1, 2], "supported")
    _claim(cs, [3], "contradicted")
    assert asyncio.run(cs.claimed_span_ids([2, 3, 99])) == {2, 3}
    assert asyncio.run(cs.claimed_span_ids([99])) == set()
    assert asyncio.run(cs.claimed_span_ids([])) == set()
    assert asyncio.run(cs.claimed_span_ids()) == {1, 2, 3}


def test_claimed_span_ids_is_one_query_for_many_ids(tmp_path):
    """A repair asks for every turn of an agent; each query reads the table."""
    cs = _store(tmp_path)
    _claim(cs, [1, 4000], "supported")
    seen = []
    cs._conn.set_trace_callback(seen.append)
    assert asyncio.run(cs.claimed_span_ids(list(range(1, 5001)))) == {1, 4000}
    assert len([q for q in seen if q.lstrip().upper().startswith("SELECT")]) == 1


def test_unchecked_spans_passes_the_ids(monkeypatch):
    """B: _unchecked_spans must pass its ids to claimed_span_ids."""
    seen = []

    async def _spy(self, span_ids=None):
        seen.append(span_ids)
        return set()

    monkeypatch.setattr(ClaimStore, "claimed_span_ids", _spy)

    async def _covered(self, extractor_id, target, span_ids):
        return set()

    monkeypatch.setattr(ClaimStore, "covered_span_ids", _covered)

    asyncio.run(a._unchecked_spans(ClaimStore(db_path=":memory:"), [4, 5, 6], "t"))
    assert seen and seen[0] == [4, 5, 6]
