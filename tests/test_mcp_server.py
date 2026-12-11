"""Tests for taosmd.mcp_server — the MCP activation surface (#84).

Skips cleanly when the optional ``mcp`` SDK is not installed. Offline + fast:
the server is built against an isolated tmp data dir and the vector embedder is
patched (same deterministic hash vector as tests/test_http_server.py and
tests/test_api.py) so no ONNX/QMD model is needed.

We don't spin up a full MCP client; instead we exercise the underlying tool
callables that FastMCP registers, which is where all the service-layer routing
lives.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from taosmd import api as taosmd_api
from taosmd import mcp_server


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so search finds matching text."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = hash(text) & 0xFFFFFFFF
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Build an MCP server against an isolated data dir with a patched embedder.

    Yields the configured FastMCP instance. Initialises the stores on the
    server's service-loop thread (so the thread-affine SQLite connections live
    where the tools will use them), then tears everything down cleanly.
    """
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    mcp = mcp_server.build_server(data_dir=str(data_dir))
    loop = mcp._taosmd_service_loop

    stores = loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    try:
        yield mcp
    finally:
        for s in list(taosmd_api._stores_cache.values()):
            for store in (s.get("archive"), s.get("vector"), s.get("kg")):
                if store and hasattr(store, "close"):
                    try:
                        loop.run(store.close())
                    except Exception:
                        pass
        loop.close()


async def _call(mcp, name: str, args: dict):
    """Invoke a registered tool by name and return its decoded JSON result.

    FastMCP returns either a list of content blocks (for dict results) or a
    ``(content, {"result": ...})`` tuple (for list results) depending on the
    return type. Prefer the structured tuple payload when present (clean list);
    otherwise decode the JSON out of the single text content block (dict).
    """
    result = await mcp.call_tool(name, args)
    if isinstance(result, tuple):
        structured = result[1]
        if isinstance(structured, dict) and "result" in structured:
            return structured["result"]
        return structured
    if not result:
        return []
    return json.loads(result[0].text)


def test_import_taosmd_without_touching_mcp():
    """Importing the package works (mcp imported lazily, never at import time)."""
    import taosmd  # noqa: PLC0415

    assert hasattr(taosmd, "mcp_server")


def test_registers_expected_tools(server):
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert {
        "memory_ingest",
        "memory_search",
        "memory_pending_list",
        "memory_pending_resolve",
        "memory_stats",
    } <= names


def test_registers_full_tool_set(server):
    """Every tool build_server registers must be present; a silently dropped
    tool fails this test."""
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "memory_ingest",
        "memory_search",
        "memory_answer_context",
        "memory_list_projects",
        "memory_list_collections",
        "memory_list_shelves",
        "memory_pending_list",
        "memory_pending_resolve",
        "memory_stats",
        "a2a_channels",
        "a2a_members",
        "a2a_send",
        "a2a_read",
        "a2a_join",
        "task_add",
        "task_ready",
        "task_prime",
        "task_update",
        "task_edge",
    }


def test_ingest_then_search_roundtrip(server):
    out = asyncio.run(_call(
        server,
        "memory_ingest",
        {"text": "The MCP server ships on the feat/mcp-server branch.", "agent": "mcp-test"},
    ))
    assert out["archived"] == 1
    assert out["agent"] == "mcp-test"

    hits = asyncio.run(_call(
        server,
        "memory_search",
        {"query": "The MCP server ships on the feat/mcp-server branch.", "agent": "mcp-test"},
    ))
    assert hits, "expected the ingested text to be retrievable"
    assert "MCP server" in hits[0]["text"]


def test_mcp_search_scoreless_archive_hit_none(server, monkeypatch):
    """Through MCP, a scoreless archive hit returns confidence 0.0 and
    score_kind 'none' (archive FTS exposes no numeric score, never
    'bm25-rank').

    The vector store indexes the same text as the archive and would normally
    win the dedup, so suppress the vector adapter to let the archive hit
    surface on its own.
    """
    import taosmd.retrieval as _retrieval

    monkeypatch.setattr(_retrieval, "_adapt_vector", lambda *a, **k: [])

    asyncio.run(
        _call(
            server,
            "memory_ingest",
            {"text": "the quick brown fox jumps over the lazy dog", "agent": "mcp-arch"},
        )
    )
    hits = asyncio.run(
        _call(
            server,
            "memory_search",
            {"query": "quick brown fox", "agent": "mcp-arch"},
        )
    )
    assert hits, "expected an archive hit"
    hit = hits[0]
    assert hit["source"] == "archive", hit
    assert hit["confidence"] == 0.0, hit
    assert hit["score_kind"] == "none", hit


def test_stats_reports_count(server):
    asyncio.run(_call(
        server,
        "memory_ingest",
        {"text": "Counting chunks for the stats tool.", "agent": "mcp-stats"},
    ))
    out = asyncio.run(_call(server, "memory_stats", {"agent": "mcp-stats"}))
    assert out["agent"] == "mcp-stats"
    assert out["registered"] is True
    # ingest registers the agent and stamps last_ingest_at.
    assert out["last_ingest_at"] >= 1


def test_pending_list_empty(server):
    out = asyncio.run(_call(server, "memory_pending_list", {"agent": "mcp-test"}))
    assert out == []


def test_a2a_send_with_refs_and_blocks(server):
    """a2a_send with refs+blocks -> a2a_read returns them verbatim (taOSmd #211)."""
    refs = [
        {"kind": "doc", "title": "Spec", "uri": "https://example.com/spec",
         "sha256": "deadbeef", "doc_id": "spec-1", "version": 2, "for": ["agentA"],
         "summary": "API spec"},
        {"kind": "log", "title": "CI Log", "uri": "https://example.com/log",
         "sha256": None, "doc_id": None, "version": None, "for": None,
         "summary": None},
    ]
    blocks = [
        {"kind": "tool_call", "tool": "search", "args": {"query": "hello"}},
        {"kind": "tool_result", "result": "found 3 items"},
    ]
    receipt = asyncio.run(_call(
        server,
        "a2a_send",
        {"channel": "mcp-env", "sender": "mcp-agent", "body": "mcp envelope msg",
         "refs": refs, "blocks": blocks},
    ))
    assert receipt["refs"] == refs
    assert receipt["blocks"] == blocks

    msgs = asyncio.run(_call(
        server,
        "a2a_read",
        {"channel": "mcp-env"},
    ))
    assert len(msgs) == 1
    assert msgs[0]["refs"] == refs
    assert msgs[0]["blocks"] == blocks
