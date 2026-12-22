"""Tests for the ``stores`` block on ``GET /stats`` (``dashboard_stats``).

One tile per store: kg, vector, archive, catalog, crystals.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import http_server
from taosmd.archive import ArchiveStore
from taosmd.crystallize import CrystalStore
from taosmd.knowledge_graph import TemporalKnowledgeGraph
from taosmd.session_catalog import SessionCatalog
from taosmd.vector_memory import VectorMemory


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so ingest does not need ONNX/QMD."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Isolated data dir with a clean stores cache for each test."""
    d = tmp_path / "taosmd-data"
    d.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    yield d
    # Force-close cached stores so SQLite handles release before tmp cleanup.
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _setup_stores(data_dir):
    """Init the cached stores and patch the embedder; return the stores dict."""
    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)
    return stores


def test_stores_block_present_after_ingest_and_kg_triple(data_dir):
    stores = _setup_stores(data_dir)
    asyncio.run(
        taosmd_api.ingest(
            "A stats memory for the overview.", agent="s", data_dir=str(data_dir)
        )
    )
    asyncio.run(stores["kg"].add_triple("the-user", "prefers", "dark mode"))
    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))

    assert "stores" in out, out
    s = out["stores"]
    assert set(s) == {"kg", "vector", "archive", "catalog", "crystals"}

    assert set(s["kg"]) == {"entities", "triples", "active_triples"}
    assert s["kg"]["triples"] >= 1
    assert isinstance(s["kg"]["entities"], int)
    assert isinstance(s["kg"]["active_triples"], int)

    assert set(s["vector"]) == {"count"}
    assert s["vector"]["count"] >= 1
    assert isinstance(s["vector"]["count"], int)

    assert set(s["archive"]) == {"total_events", "disk_usage_mb"}
    assert s["archive"]["total_events"] >= 1
    assert isinstance(s["archive"]["total_events"], int)
    assert isinstance(s["archive"]["disk_usage_mb"], float)

    # Fresh data dir: no catalog or crystals db, both report integer zeros.
    assert s["catalog"] == {"total_sessions": 0}
    assert isinstance(s["catalog"]["total_sessions"], int)
    assert s["crystals"] == {"total_crystals": 0, "with_lessons": 0}
    assert isinstance(s["crystals"]["total_crystals"], int)
    assert isinstance(s["crystals"]["with_lessons"], int)


def test_stores_crystals_counts_an_existing_db(data_dir):
    """A crystals.db with one lesson-bearing crystal reports (1, 1)."""
    _setup_stores(data_dir)
    db_path = data_dir / "crystals.db"
    store = CrystalStore(db_path=str(db_path))
    asyncio.run(store.init())
    store._conn.execute(
        """INSERT OR REPLACE INTO crystals
           (id, session_id, agent_name, narrative, outcomes, lessons,
            files_affected, turn_count, duration_seconds, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            "c1",
            "s1",
            "agent",
            "narrative",
            "[]",
            '["lesson one"]',
            "[]",
            1,
            0.0,
            time.time(),
        ),
    )
    store._conn.commit()
    asyncio.run(store.close())

    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))
    assert out["stores"]["crystals"] == {"total_crystals": 1, "with_lessons": 1}


def test_stores_zeros_when_catalog_and_crystals_absent(data_dir):
    """Fresh data dir: catalog and crystals report zeros and are never created."""
    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))
    assert out["stores"]["catalog"] == {"total_sessions": 0}
    assert out["stores"]["crystals"] == {"total_crystals": 0, "with_lessons": 0}
    assert not (data_dir / "session-catalog.db").exists()
    assert not (data_dir / "crystals.db").exists()


def test_stores_crystals_empty_lessons_reports_zero(data_dir):
    """A crystal whose lessons are the empty '[]' sentinel reports with_lessons 0.

    CrystalStore persists an empty lesson list as the literal '[]' (schema
    default `lessons TEXT NOT NULL DEFAULT '[]'`, inserted via json.dumps), so
    the with_lessons predicate `lessons != '[]'` must exclude it.
    """
    _setup_stores(data_dir)
    db_path = data_dir / "crystals.db"
    store = CrystalStore(db_path=str(db_path))
    asyncio.run(store.init())
    store._conn.execute(
        """INSERT OR REPLACE INTO crystals
           (id, session_id, agent_name, narrative, outcomes, lessons,
            files_affected, turn_count, duration_seconds, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            "c-empty",
            "s1",
            "agent",
            "narrative",
            "[]",
            "[]",
            "[]",
            1,
            0.0,
            time.time(),
        ),
    )
    store._conn.commit()
    asyncio.run(store.close())

    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))
    assert out["stores"]["crystals"] == {"total_crystals": 1, "with_lessons": 0}


def test_stores_catalog_counts_populated_db(data_dir):
    """An existing session-catalog.db reports its real total_sessions, not 0."""
    _setup_stores(data_dir)
    cat_db = data_dir / "session-catalog.db"
    catalog = SessionCatalog(db_path=str(cat_db))
    asyncio.run(catalog.init())
    catalog._conn.execute(
        """INSERT INTO sessions
           (date, start_time, end_time, topic, description, category,
            archive_file, line_start, line_end, split_file, turn_count,
            tier, partial, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            "2026-01-01",
            1.0,
            2.0,
            "topic",
            "description",
            "other",
            "archive.jsonl",
            1,
            5,
            "",
            3,
            1,
            0,
            time.time(),
        ),
    )
    catalog._conn.commit()
    asyncio.run(catalog.close())

    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))
    assert out["stores"]["catalog"] == {"total_sessions": 1}
    assert isinstance(out["stores"]["catalog"]["total_sessions"], int)


def _get(url: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_dashboard_stats_default_data_dir_reports_zero_stores(monkeypatch, tmp_path):
    """dashboard_stats() with no data_dir works on the default install (HOME/.taosmd).

    data_dir=None everywhere: HOME monkeypatched to tmp_path, TAOSMD_DATA_DIR
    removed. The module-level default dir is patched too, because it was computed
    at import time and would otherwise point at the real HOME.
    """
    from taosmd import config as taosmd_config

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("TAOSMD_DATA_DIR", raising=False)
    monkeypatch.setattr(taosmd_api, "_DEFAULT_DATA_DIR", str(home / ".taosmd"))
    monkeypatch.setattr(taosmd_config, "_DEFAULT_DATA_DIR", str(home / ".taosmd"))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    stores = asyncio.run(taosmd_api._ensure_stores(None))
    _patch_embedder(stores)
    try:
        out = asyncio.run(taosmd_api.dashboard_stats())
    finally:
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass
    assert (home / ".taosmd").exists()
    s = out["stores"]
    assert set(s) == {"kg", "vector", "archive", "catalog", "crystals"}
    assert s["catalog"] == {"total_sessions": 0}
    assert isinstance(s["catalog"]["total_sessions"], int)
    assert s["crystals"] == {"total_crystals": 0, "with_lessons": 0}
    assert isinstance(s["crystals"]["total_crystals"], int)
    assert isinstance(s["crystals"]["with_lessons"], int)


def test_stats_endpoint_default_data_dir_returns_stores_block(monkeypatch, tmp_path):
    """GET /stats on a server started with data_dir=None (default install).

    HOME at tmp_path, TAOSMD_DATA_DIR removed, server built with
    make_server(host, port, None). The module-level default dir is patched too,
    because it was computed at import time and would otherwise point at the real HOME.
    """
    from taosmd import config as taosmd_config

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("TAOSMD_DATA_DIR", raising=False)
    monkeypatch.setattr(taosmd_api, "_DEFAULT_DATA_DIR", str(home / ".taosmd"))
    monkeypatch.setattr(taosmd_config, "_DEFAULT_DATA_DIR", str(home / ".taosmd"))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=None)
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(None))
    _patch_embedder(stores)
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _get(f"http://{host}:{port}/stats")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    httpd.service_loop.run(store.close())
                except Exception:
                    pass
        httpd.service_loop.close()

    assert status == 200, body
    assert (home / ".taosmd").exists()
    assert set(body["stores"]) == {"kg", "vector", "archive", "catalog", "crystals"}
    assert body["stores"]["catalog"] == {"total_sessions": 0}
    assert isinstance(body["stores"]["catalog"]["total_sessions"], int)
    assert body["stores"]["crystals"] == {"total_crystals": 0, "with_lessons": 0}
    assert isinstance(body["stores"]["crystals"]["total_crystals"], int)
    assert isinstance(body["stores"]["crystals"]["with_lessons"], int)


def test_dashboard_stats_calls_archive_stats_once(data_dir):
    """dashboard_stats must not call archive.stats() twice (RED on master)."""
    stores = _setup_stores(data_dir)
    asyncio.run(
        taosmd_api.ingest(
            "A stats memory for the overview.", agent="s", data_dir=str(data_dir)
        )
    )
    arc = stores["archive"]
    calls = {"n": 0}
    real_stats = arc.stats

    async def _counting():
        calls["n"] += 1
        return await real_stats()

    arc.stats = _counting  # type: ignore[assignment]
    out = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))

    assert calls["n"] == 1
    # stores.archive must still match the totals from that one call.
    arc_s = asyncio.run(real_stats())
    assert out["stores"]["archive"] == {
        "total_events": int(arc_s["total_events"]),
        "disk_usage_mb": float(arc_s["disk_usage_mb"]),
    }


# ---------------------------------------------------------------------------
# Public store_stats: the same block from stores the caller already holds
# ---------------------------------------------------------------------------

_ZERO_BLOCK = {
    "kg": {"entities": 0, "triples": 0, "active_triples": 0},
    "vector": {"count": 0},
    "archive": {"total_events": 0, "disk_usage_mb": 0.0},
    "catalog": {"total_sessions": 0},
    "crystals": {"total_crystals": 0, "with_lessons": 0},
}


@pytest.fixture
def held_stores(tmp_path, monkeypatch):
    """A kg and an archive the caller opened; opening any other store fails."""

    async def _refuse(data_dir=None):
        raise AssertionError("store_stats must not open stores of its own")

    monkeypatch.setattr(taosmd_api, "_ensure_stores", _refuse)
    kg = TemporalKnowledgeGraph(db_path=str(tmp_path / "knowledge-graph.db"))
    archive = ArchiveStore(
        archive_dir=str(tmp_path / "archive"),
        index_path=str(tmp_path / "archive-index.db"),
    )
    asyncio.run(kg.init())
    asyncio.run(archive.init())
    yield {"kg": kg, "archive": archive}
    asyncio.run(kg.close())
    asyncio.run(archive.close())


def _store_stats(stores, data_dir):
    from taosmd import store_stats

    return asyncio.run(store_stats(stores=stores, data_dir=str(data_dir)))


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_store_stats_without_a_vector_store_opens_and_creates_nothing(
    held_stores, tmp_path, caplog
):
    asyncio.run(held_stores["kg"].add_triple("the-user", "prefers", "dark mode"))
    asyncio.run(held_stores["archive"].record("conversation", {"content": "hello"}))
    before = sorted(p.name for p in tmp_path.iterdir())

    out = _store_stats(held_stores, tmp_path)

    assert set(out) == set(_ZERO_BLOCK)
    assert out["kg"]["triples"] == 1
    assert out["archive"]["total_events"] == 1
    assert out["vector"] == {"count": 0}
    assert _warnings(caplog) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_store_stats_counts_the_vectors_on_disk(held_stores, tmp_path, caplog):
    async def _write():
        vmem = VectorMemory(
            db_path=str(tmp_path / "vector-memory.db"), embed_mode="qmd", data_dir=str(tmp_path)
        )
        await vmem.init()
        _patch_embedder({"vector": vmem})
        await vmem.add("first")
        await vmem.add("second")
        await vmem.close()

    asyncio.run(_write())
    assert _store_stats(held_stores, tmp_path)["vector"] == {"count": 2}
    assert _warnings(caplog) == []


def test_store_stats_with_no_stores_reports_zeros_quietly(tmp_path, caplog):
    assert _store_stats({}, tmp_path) == _ZERO_BLOCK
    assert _warnings(caplog) == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["kg", "vector", "archive"])
def test_store_stats_warns_when_a_store_it_was_given_fails(name, tmp_path, caplog):
    class _Broken:
        async def stats(self):
            raise RuntimeError("broken store")

    assert _store_stats({name: _Broken()}, tmp_path) == _ZERO_BLOCK
    assert _warnings(caplog) == [f"taosmd: {name} stats failed"]


def test_store_stats_warns_about_an_unreadable_vector_file(tmp_path, caplog):
    (tmp_path / "vector-memory.db").write_bytes(b"not a database, long enough to be read as one")
    assert _store_stats({}, tmp_path) == _ZERO_BLOCK
    assert len(_warnings(caplog)) == 1
    assert "vector stats failed" in _warnings(caplog)[0]


def test_store_stats_matches_the_dashboard_block(data_dir):
    stores = _setup_stores(data_dir)
    asyncio.run(
        taosmd_api.ingest("A memory for the overview.", agent="s", data_dir=str(data_dir))
    )
    block = asyncio.run(taosmd_api.dashboard_stats(data_dir=str(data_dir)))["stores"]
    assert block["vector"] == {"count": 1}
    assert _store_stats(stores, data_dir) == block
