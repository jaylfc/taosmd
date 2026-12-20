"""Tests for the fast strategy's archive recall pass (task tsk-zfc33p).

Real stores in a tmp data dir, through ``taosmd.search`` with the lite-pi
recipe (strategy ``fast``) active, and through ``taosmd.answer_context``.

The ``lite-pi`` tier is CPU-only: turns are archived but often never embedded,
so on origin/master the fast branch never queries the archive unless the
intent router happens to pick it as primary or secondary. These tests prove
the extra cheap lexical archive pass restores recall without changing anything
else in the fast branch.
"""

from __future__ import annotations
import hashlib

import asyncio
import time
from pathlib import Path

import pytest

import taosmd
from taosmd import api as taosmd_api
from taosmd import intent_classifier
from taosmd.agents import ensure_agent
from taosmd.recipes import apply_recipe

# A single-term query: no intent pattern matches it, so the router resolves to
# exploratory (primary=vector, secondary=kg) and archive is neither primary nor
# secondary. A single term also works with the current search_fts, which passes
# the raw question to FTS5 MATCH (the tokenise-the-question card is a separate,
# not-yet-merged dependency).
QUERY = "deploy"
TEXT = "deploy check: rotate the lantern at 04:00"


def _patch_embedder(stores: dict) -> None:
    """Replace embed() with a deterministic hash vector (no ONNX/QMD needed)."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


def _setup(data_dir: str) -> dict:
    stores = asyncio.run(taosmd_api._ensure_stores(data_dir))
    _patch_embedder(stores)
    return stores


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = str(tmp_path / "taosmd-data")
    Path(d).mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    yield d
    # Release SQLite handles before pytest removes tmp_path.
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _lite_pi(data_dir: str, agent: str) -> None:
    """Register the agent and activate the lite-pi (fast) recipe."""
    ensure_agent(agent, data_dir=data_dir)
    apply_recipe(agent, "lite-pi", data_dir=data_dir)


def _archive_only(data_dir: str, agent: str, text: str) -> None:
    """Write a turn to the archive only: no ingest, no vector embedding."""
    stores = _setup(data_dir)
    asyncio.run(
        stores["archive"].record(
            "conversation", {"content": text}, agent_name=agent, summary=text
        )
    )


def _search(data_dir: str, agent: str, query: str = QUERY, limit: int = 5):
    return asyncio.run(taosmd.search(query, agent=agent, data_dir=data_dir, limit=limit))


def test_archive_only_turn_found_by_fast_lite_pi(data_dir):
    """(a) Archive-only turn is returned by lite-pi/fast search. Fails on master."""
    agent = "pi-agent"
    _lite_pi(data_dir, agent)
    _archive_only(data_dir, agent, TEXT)

    hits = _search(data_dir, agent)
    texts = {h["text"] for h in hits}
    assert TEXT in texts, f"archive-only turn not found: {texts}"


def test_archive_only_turn_scoped_to_agent(data_dir):
    """(b) Archive-only turn by agent A is NOT returned to agent B."""
    owner = "agent-a"
    stranger = "agent-b"
    _lite_pi(data_dir, owner)
    _lite_pi(data_dir, stranger)
    _archive_only(data_dir, owner, TEXT)

    hits = _search(data_dir, stranger)
    assert TEXT not in {h["text"] for h in hits}, (
        f"archive-only turn leaked to another agent: {[h['text'] for h in hits]}"
    )


def test_archive_queried_once_when_primary(data_dir, monkeypatch):
    """(c) Router picks archive as primary -> archive is queried once, not twice."""
    agent = "primary-agent"
    _lite_pi(data_dir, agent)
    stores = _setup(data_dir)
    arc = stores["archive"]
    asyncio.run(arc.record("conversation", {"content": TEXT}, agent_name=agent, summary=TEXT))

    calls = []
    original = arc.search_fts

    async def spy(query, limit=20):
        calls.append(query)
        return await original(query, limit=limit)

    arc.search_fts = spy  # type: ignore[method-assign]

    monkeypatch.setattr(
        intent_classifier,
        "get_search_strategy",
        lambda q: {"primary": "archive", "secondary": "kg", "tertiary": "vector"},
    )
    try:
        hits = _search(data_dir, agent)
    finally:
        monkeypatch.undo()

    assert len(calls) == 1, f"archive searched {len(calls)} times, expected 1: {calls}"
    assert TEXT in {h["text"] for h in hits}


def test_archive_extra_pass_latency_under_bound(data_dir):
    """(d) Archive lexical pass on 5,000 archived turns: p50 under a generous bound."""
    agent = "latency-agent"
    _lite_pi(data_dir, agent)
    stores = _setup(data_dir)
    arc = stores["archive"]

    n = 5000
    for i in range(n):
        asyncio.run(
            arc.record(
                "conversation",
                {"content": f"routine log entry {i}"},
                agent_name=agent,
                summary=f"routine log entry {i}",
            )
        )
    # Target turn that only the archive pass can surface.
    asyncio.run(arc.record("conversation", {"content": TEXT}, agent_name=agent, summary=TEXT))

    fetch_limit = max(5 * 3, 5)

    async def bench():
        await arc.search_fts(QUERY, limit=fetch_limit)  # warmup
        times: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            await arc.search_fts(QUERY, limit=fetch_limit)
            times.append((time.perf_counter() - t0) * 1000.0)
        return times

    times = asyncio.run(bench())
    times.sort()
    p50 = times[len(times) // 2]
    assert p50 < 500.0, f"archive pass p50 {p50:.2f} ms too slow"
    print(f"\narchive pass p50 over 5,000 turns: {p50:.2f} ms")


def test_archive_only_turn_found_in_answer_context(data_dir):
    """Archive-only turn surfaces through answer_context with lite-pi active."""
    agent = "pi-agent"
    _lite_pi(data_dir, agent)
    _archive_only(data_dir, agent, TEXT)

    out = asyncio.run(
        taosmd.answer_context(QUERY, agent=agent, data_dir=data_dir, budget_tokens=2000)
    )
    assert TEXT in out["context"], f"archive-only turn not in answer context: {out['context']!r}"
