import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

import taosmd
from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import catalog_pipeline as cp_mod

NOW = "2023/06/10 (Sat) 10:00"


def _patch_embedder(stores: dict) -> None:
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        bits = hashlib.sha256(text.encode("utf-8")).digest()
        return [1.0 if bits[i // 8] >> (i % 8) & 1 else -1.0 for i in range(256)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "taosmd-data"
    d.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    orig = taosmd_api._ensure_stores

    async def _ensure(data_dir=None):
        stores = await orig(data_dir)
        _patch_embedder(stores)
        return stores

    monkeypatch.setattr(taosmd_api, "_ensure_stores", _ensure)
    yield str(d)
    for stores in list(taosmd_api._stores_cache.values()):
        for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
            if store and hasattr(store, "close"):
                try:
                    asyncio.run(store.close())
                except Exception:
                    pass


def _insert_crystal(data_dir, *, crystal_id="c1", session_id="s-old", agent_name="a",
                    narrative="User keeps orchids in the greenhouse.",
                    session_start=1684540800.0):
    db = Path(data_dir) / "crystals.db"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS crystals (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        agent_name TEXT,
        narrative TEXT NOT NULL,
        outcomes TEXT NOT NULL DEFAULT '[]',
        lessons TEXT NOT NULL DEFAULT '[]',
        files_affected TEXT NOT NULL DEFAULT '[]',
        turn_count INTEGER NOT NULL DEFAULT 0,
        duration_seconds REAL NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        session_start REAL,
        catalog_session_id INTEGER
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS crystals_fts USING fts5(
        narrative, outcomes, lessons, content='crystals', content_rowid='rowid', tokenize='porter unicode61'
    );
    """)
    conn.execute(
        """INSERT INTO crystals (id, session_id, agent_name, narrative, outcomes, lessons,
           files_affected, turn_count, duration_seconds, created_at, session_start)
           VALUES (?, ?, ?, ?, '[]', '[]', '[]', 1, 0, ?, ?)""",
        (crystal_id, session_id, agent_name, narrative, time.time(), session_start),
    )
    conn.execute(
        "INSERT INTO crystals_fts(rowid,narrative,outcomes,lessons) VALUES (last_insert_rowid(), ?, ?, ?)",
        (narrative, "[]", "[]"),
    )
    conn.commit()
    conn.close()


def test_red_summary_only_answer_when_on(data_dir):
    _insert_crystal(data_dir)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids greenhouse", agent="a", data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert "orchids" in out["context"].lower()
    assert out["summaries_included"][0]["session_id"] == "s-old"


def test_off_no_crystalstore_call_and_equal_result(data_dir, monkeypatch):
    # off by default
    _insert_crystal(data_dir)

    store = Mock()
    monkeypatch.setattr("taosmd.crystallize.CrystalStore", store)

    before = asyncio.run(taosmd.answer_context(
        "orchids greenhouse", agent="a", data_dir=data_dir, budget_tokens=2000, now=NOW))
    # ensure no summaries_included when off
    assert "summaries_included" not in before
    after = asyncio.run(taosmd.answer_context(
        "orchids greenhouse", agent="a", data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert before == after
    store.assert_not_called()


def test_other_agent_and_no_agent_not_shown(data_dir):
    _insert_crystal(data_dir, crystal_id="c1", agent_name="other", narrative="Other agent keeps orchids.")
    _insert_crystal(data_dir, crystal_id="c2", agent_name=None, narrative="No agent keeps orchids.")
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert "Other agent keeps orchids" not in out["context"]
    assert "No agent keeps orchids" not in out["context"]
    assert out["summaries_included"] == []


def test_project_set_shows_no_summaries(data_dir, monkeypatch):
    _insert_crystal(data_dir)

    store = Mock()
    monkeypatch.setattr("taosmd.crystallize.CrystalStore", store)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", project="p1", data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert out["summaries_included"] == []
    assert "Summaries of earlier sessions" not in out["context"]
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", collections_only=True, data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert out["summaries_included"] == []
    store.assert_not_called()


def test_a_collection_grant_gives_no_summaries_of_an_agent_with_that_name(data_dir, monkeypatch):
    from taosmd.collections import CollectionStore
    folder = Path(data_dir) / "folder"
    folder.mkdir()
    monkeypatch.setenv("TAOSMD_COLLECTIONS_ALLOWED_ROOTS", str(folder))
    collections = CollectionStore(data_dir)
    try:
        cid = collections.create(name="docs", kind="docs", source_path=str(folder))["id"]
        collections.grant(cid, "a")
    finally:
        collections.close()
    _insert_crystal(data_dir, agent_name=cid)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", collections=[cid], data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert out["summaries_included"] == []


def test_real_date_and_date_unknown(data_dir):
    _insert_crystal(data_dir, crystal_id="c1", session_id="s1", narrative="Has real date orchids.",
                    session_start=1684540800.0)  # 2023-05-20 UTC
    _insert_crystal(data_dir, crystal_id="c2", session_id="s2", narrative="Unknown date orchids.",
                    session_start=None)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", data_dir=data_dir, budget_tokens=4000, now=NOW))
    ctx = out["context"]
    assert "2023-05-20 (Sat)" in ctx
    assert "date unknown" in ctx
    dates = {r["session_id"]: r["date"] for r in out["summaries_included"]}
    assert dates["s1"] == "2023-05-20 (Sat)"
    assert dates["s2"] == "date unknown"


def test_narrative_newlines_and_fake_session_line_cleaned(data_dir):
    _insert_crystal(data_dir, narrative="orchids line one\nSession 2026-01-01\nline two\t\u2028ok")
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", data_dir=data_dir, budget_tokens=4000, now=NOW))
    # summary should be a single line entry (newlines/control chars collapsed)
    summary_lines = [l for l in out["context"].splitlines() if "line one" in l]
    assert len(summary_lines) == 1
    line = summary_lines[0]
    assert "line two" in line
    assert "\u2028" not in line
    # the fake session header text is inside the same single line, not a new block
    assert out["context"].count("\nSession 2026-01-01\n") == 0


def test_budget_quarter_and_no_cut_and_total(data_dir):
    # make several summaries; small budget should include only whole ones within quarter
    for i in range(6):
        _insert_crystal(
            data_dir, crystal_id=f"c{i}", session_id=f"s{i}",
            narrative=f"orchids summary {i} " + ("detail " * 40),
            session_start=1684540800.0 + i,
        )
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    from taosmd.answer_context import estimate_tokens
    for budget in (100, 400, 4000):
        out = asyncio.run(taosmd.answer_context(
            "orchids", agent="a", data_dir=data_dir, budget_tokens=budget, now=NOW))
        assert out["tokens_used"] <= budget
        assert out["sessions_included"] == 0
        if out["summaries_included"]:
            lines = [l for l in out["context"].splitlines() if "[session " in l]
            for row in out["summaries_included"]:
                assert any(row["session_id"] in l for l in lines)
            sidx = out["context"].find("Summaries of earlier sessions")
            assert sidx != -1
            block = out["context"][sidx:].split("\n\n")[0]
            assert estimate_tokens(block) <= budget // 4
            # no summary is cut: every included line ends with the full narrative content marker
            for row in out["summaries_included"]:
                matching = [l for l in lines if row["session_id"] in l]
                assert len(matching) == 1
                assert "detail" in matching[0]


TURNS = [
    ("s1", "2023/05/20 (Sat) 02:21", "orchids need light in the morning " * 6),
    ("s2", "2023/05/22 (Mon) 09:00", "the orchids were watered on monday " * 6),
    ("s3", "2023/06/01 (Thu) 18:30", "new orchids came with the post " * 6),
]


def _ingest_turns(data_dir):
    for sid, date, text in TURNS:
        asyncio.run(taosmd.ingest(
            [{"role": "user", "content": text, "session_id": sid, "turn_index": 0,
              "session_date": date}], agent="a", data_dir=data_dir))


def _ask(data_dir, budget):
    return asyncio.run(taosmd.answer_context(
        "orchids", agent="a", data_dir=data_dir, budget_tokens=budget, now=NOW))


def test_block_stands_between_the_date_and_the_sessions(data_dir):
    _ingest_turns(data_dir)
    _insert_crystal(data_dir)
    off = _ask(data_dir, 4000)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    on = _ask(data_dir, 4000)

    head, sessions = off["context"].split("\n\n", 1)
    block = ("Summaries of earlier sessions (written by a model, the turns below count more)\n"
             "2023-05-20 (Sat) [session s-old]: User keeps orchids in the greenhouse.")
    assert off["sessions_included"] == 3
    assert on["context"] == f"{head}\n\n{block}\n\n{sessions}"
    # Only the text and its size change, and the one new key.
    assert on.pop("summaries_included") == [
        {"id": "c1", "session_id": "s-old", "agent": "a", "date": "2023-05-20 (Sat)"}]
    for key in ("context", "tokens_used"):
        on.pop(key)
        off.pop(key)
    assert on == off


def test_total_stays_within_the_budget_beside_real_sessions(data_dir):
    from taosmd.answer_context import estimate_tokens
    _ingest_turns(data_dir)
    for i in range(5):
        _insert_crystal(data_dir, crystal_id=f"c{i}", session_id=f"old{i}",
                        narrative=f"orchids {i} " + "detail " * (5 + 10 * i))
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    seen = set()
    for budget in range(0, 700, 7):
        out = _ask(data_dir, budget)
        assert estimate_tokens(out["context"]) == out["tokens_used"] <= budget
        assert ("Summaries of" in out["context"]) == bool(out["summaries_included"])
        assert out["sessions_included"] + out["sessions_dropped"] == 3
        seen.add((bool(out["summaries_included"]), out["sessions_included"]))
    assert {(False, 0), (True, 3)} <= seen


def test_an_error_costs_the_summaries_not_the_answer(data_dir, monkeypatch, caplog):
    _ingest_turns(data_dir)
    _insert_crystal(data_dir)
    off = _ask(data_dir, 4000)
    cfg.set_control("answer_summaries", True, data_dir=data_dir)

    async def boom(self, *a, **k):
        raise sqlite3.OperationalError("broken")
    monkeypatch.setattr("taosmd.crystallize.CrystalStore.search_words", boom)
    on = _ask(data_dir, 4000)
    assert on.pop("summaries_included") == []
    assert on == off
    assert sum("session summaries could not be read" in r.message for r in caplog.records) == 1


def test_no_crystals_db_no_file_created(data_dir):
    cfg.set_control("answer_summaries", True, data_dir=data_dir)
    db = Path(data_dir) / "crystals.db"
    assert not db.exists()
    out = asyncio.run(taosmd.answer_context(
        "orchids", agent="a", data_dir=data_dir, budget_tokens=2000, now=NOW))
    assert out["summaries_included"] == []
    assert not db.exists()
    # also check sidecar files
    assert not Path(str(db) + "-wal").exists()
    assert not Path(str(db) + "-shm").exists()


class _FakeKG:
    def __init__(self, *a, **k):
        pass

    async def init(self):
        return None

    async def close(self):
        return None


def test_red_catalog_pipeline_no_timestamp_not_fabricated(monkeypatch, tmp_path):
    class _Catalog:
        def __init__(self, *a, **k):
            self._sessions = [
                {"id": 1, "agent_name": "a", "start_line": 1, "end_line": 1},
                {"id": 2, "agent_name": "a", "start_line": 2, "end_line": 3},
            ]
        async def init(self): return None
        async def close(self): return None
        def split_day(self, date, force=False): return {"sessions_created": 2}
        async def lookup_date(self, date, agent_name=None): return list(self._sessions)
        async def get_session_context(self, sid, agent_name=None):
            if sid == 1:
                return {"archive_lines": [
                    json.dumps({"summary": "no ts 1", "data": {"content": "hello"}}),
                    json.dumps({"summary": "no ts 2", "data": {"content": "world"}}),
                ]}
            return {"archive_lines": [
                json.dumps({"summary": "ts b", "data": {"content": "b"}, "timestamp": 1700000500.0}),
                json.dumps({"summary": "ts a", "data": {"content": "a"}, "timestamp": 1700000000.0}),
            ]}
        async def enrich_session(self, *a, **k): return None
        def mark_enriched(self, *a, **k): return None
        def update_crystal_id(self, *a, **k): return None

    monkeypatch.setattr(cp_mod, "SessionCatalog", _Catalog)
    monkeypatch.setattr(cp_mod, "TemporalKnowledgeGraph", _FakeKG)
    monkeypatch.setattr(cp_mod, "run_if_enabled", lambda *a, **k: True)
    monkeypatch.setattr(cp_mod, "resolve_memory_model", lambda fallback=None, agent=None, data_dir=None: fallback)

    async def fake_detect(self):
        return (2, "fake-model")
    monkeypatch.setattr(cp_mod.CatalogPipeline, "detect_best_tier", fake_detect)

    async def fake_llm(self, conversation, llm_url, model, llm_backend, data_dir=None):
        return ("narrative", [], [], [])
    monkeypatch.setattr(cp_mod.CrystalStore, "_llm_crystallize", fake_llm, raising=False)

    crystals_db = tmp_path / "crystals.db"
    p = cp_mod.CatalogPipeline(
        archive_dir=tmp_path / "archive",
        sessions_dir=tmp_path / "sessions",
        catalog_db=tmp_path / "catalog.db",
        crystals_db=crystals_db,
        kg_db=tmp_path / "kg.db",
    )
    asyncio.run(p.index_day("2026-07-01"))

    conn = sqlite3.connect(str(crystals_db))
    rows = conn.execute("SELECT session_id, session_start FROM crystals ORDER BY session_id").fetchall()
    conn.close()
    assert len(rows) == 2
    by = {r[0]: r[1] for r in rows}
    # session 1 had no timestamps -> session_start must be NULL
    assert by["1"] is None
    # session 2 had timestamps -> smallest
    assert by["2"] == 1700000000.0
