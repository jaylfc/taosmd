"""Tests for the agent registry — multi-agent isolation primitives."""

from __future__ import annotations

import json
import time

import pytest

from taosmd.agents import (
    AgentExistsError,
    AgentNotFoundError,
    AgentRegistry,
    InvalidAgentNameError,
    LIBRARIAN_TASKS,
    FANOUT_LEVELS,
)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    return AgentRegistry(tmp_path)


# --- registration -----------------------------------------------------------


def test_register_creates_record_and_dir(registry, tmp_path):
    record = registry.register_agent("alice", display_name="Alice the Researcher")
    assert record["name"] == "alice"
    assert record["display_name"] == "Alice the Researcher"
    assert record["created_at"] > 0
    assert record["last_ingest_at"] == 0
    assert record["total_chunks"] == 0
    # Per-agent dir created eagerly
    assert (tmp_path / "agent-memory" / "alice").is_dir()
    # Registry persisted to disk
    on_disk = json.loads((tmp_path / "agents.json").read_text())
    assert on_disk["agents"][0]["name"] == "alice"


def test_register_defaults_display_name_to_name(registry):
    record = registry.register_agent("bob")
    assert record["display_name"] == "bob"


def test_register_duplicate_raises(registry):
    registry.register_agent("alice")
    with pytest.raises(AgentExistsError):
        registry.register_agent("alice")


def test_register_clobber_overwrites(registry):
    first = registry.register_agent("alice", display_name="First")
    time.sleep(0.01)
    second = registry.register_agent("alice", display_name="Second", clobber=True)
    assert second["display_name"] == "Second"
    assert second["created_at"] >= first["created_at"]
    # Still only one alice
    assert len(registry.list_agents()) == 1


# --- name validation --------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "Has Spaces",
        "UPPERCASE",
        "-starts-with-dash",
        "1starts-with-digit",
        "has.dot",
        "x" * 64,  # too long
        "has/slash",
        "has spaces",
    ],
)
def test_invalid_names_rejected(registry, bad_name):
    with pytest.raises(InvalidAgentNameError):
        registry.register_agent(bad_name)


@pytest.mark.parametrize(
    "good_name",
    [
        "alice",
        "openclaw-research",
        "agent_1",
        "x",
        "a" + "b" * 62,  # exactly 63 chars
    ],
)
def test_valid_names_accepted(registry, good_name):
    registry.register_agent(good_name)


# --- list / exists / get ----------------------------------------------------


def test_list_agents_empty(registry):
    assert registry.list_agents() == []


def test_list_agents_returns_all(registry):
    registry.register_agent("alice")
    registry.register_agent("bob")
    names = {a["name"] for a in registry.list_agents()}
    assert names == {"alice", "bob"}


def test_agent_exists(registry):
    assert registry.agent_exists("alice") is False
    registry.register_agent("alice")
    assert registry.agent_exists("alice") is True


def test_get_agent_returns_record(registry):
    registry.register_agent("alice")
    record = registry.get_agent("alice")
    assert record["name"] == "alice"


def test_get_agent_missing_raises(registry):
    with pytest.raises(AgentNotFoundError):
        registry.get_agent("nonexistent")


# --- delete -----------------------------------------------------------------


def test_delete_agent_keeps_data_by_default(registry, tmp_path):
    registry.register_agent("alice")
    agent_dir = tmp_path / "agent-memory" / "alice"
    (agent_dir / "marker.txt").write_text("hello")
    registry.delete_agent("alice")
    assert registry.agent_exists("alice") is False
    # Index files preserved unless drop_data=True
    assert (agent_dir / "marker.txt").exists()


def test_delete_agent_drop_data_removes_dir(registry, tmp_path):
    registry.register_agent("alice")
    agent_dir = tmp_path / "agent-memory" / "alice"
    (agent_dir / "marker.txt").write_text("hello")
    registry.delete_agent("alice", drop_data=True)
    assert not agent_dir.exists()


def test_delete_missing_raises(registry):
    with pytest.raises(AgentNotFoundError):
        registry.delete_agent("nonexistent")


# --- ensure_agent (back-compat lazy registration) --------------------------


def test_ensure_agent_creates_when_missing(registry):
    record = registry.ensure_agent("alice")
    assert record["name"] == "alice"
    assert registry.agent_exists("alice") is True


def test_ensure_agent_returns_existing(registry):
    first = registry.register_agent("alice", display_name="Alice")
    second = registry.ensure_agent("alice")
    assert second["display_name"] == "Alice"
    assert second["created_at"] == first["created_at"]


# --- update_stats -----------------------------------------------------------


def test_update_stats_patches_record(registry):
    registry.register_agent("alice")
    updated = registry.update_stats("alice", last_ingest_at=12345, total_chunks=42)
    assert updated["last_ingest_at"] == 12345
    assert updated["total_chunks"] == 42
    # Persisted
    again = registry.get_agent("alice")
    assert again["total_chunks"] == 42


def test_update_stats_partial(registry):
    registry.register_agent("alice")
    registry.update_stats("alice", total_chunks=10)
    registry.update_stats("alice", last_ingest_at=999)
    record = registry.get_agent("alice")
    assert record["total_chunks"] == 10
    assert record["last_ingest_at"] == 999


# --- multi-agent isolation --------------------------------------------------


def test_multiple_agents_get_separate_dirs(registry, tmp_path):
    registry.register_agent("alice")
    registry.register_agent("bob")
    assert (tmp_path / "agent-memory" / "alice").is_dir()
    assert (tmp_path / "agent-memory" / "bob").is_dir()


def test_corrupt_registry_treated_as_empty(tmp_path):
    (tmp_path / "agents.json").write_text("{not json")
    registry = AgentRegistry(tmp_path)
    assert registry.list_agents() == []
    # Recovers by overwriting on next register
    registry.register_agent("alice")
    assert registry.agent_exists("alice")


def test_atomic_write_does_not_leave_tmp_files(registry, tmp_path):
    registry.register_agent("alice")
    registry.register_agent("bob")
    # Tmp file should be cleaned up by the atomic rename
    assert not (tmp_path / "agents.json.tmp").exists()



# --- librarian config -------------------------------------------------------


def test_register_seeds_default_librarian(registry):
    registry.register_agent("alice")
    lib = registry.get_librarian("alice")
    assert lib["enabled"] is True
    # Model is now a system-wide setting — no per-agent "model" key.
    assert "model" not in lib
    assert set(lib["tasks"].keys()) == set(LIBRARIAN_TASKS)
    assert all(lib["tasks"].values())


def test_get_librarian_missing_agent_raises(registry):
    with pytest.raises(AgentNotFoundError):
        registry.get_librarian("nobody")


def test_set_librarian_master_switch(registry):
    registry.register_agent("alice")
    lib = registry.set_librarian("alice", enabled=False)
    assert lib["enabled"] is False
    # Persisted across reads
    assert registry.get_librarian("alice")["enabled"] is False


def test_set_librarian_model_redirects_to_global(registry, tmp_path, monkeypatch):
    # The per-agent model is deprecated: set_librarian(model=...) now writes
    # the system-wide config and never stores a per-agent "model" key.
    import taosmd.config as config

    monkeypatch.setenv("TAOSMD_DATA_DIR", str(tmp_path / "cfg"))
    registry.register_agent("alice")

    with pytest.warns(DeprecationWarning):
        registry.set_librarian("alice", model="ollama:qwen3:4b")
    assert "model" not in registry.get_librarian("alice")
    assert config.get_memory_model() == "ollama:qwen3:4b"

    with pytest.warns(DeprecationWarning):
        registry.set_librarian("alice", clear_model=True)
    assert config.get_memory_model() is None


def test_set_librarian_per_task_toggles(registry):
    registry.register_agent("alice")
    registry.set_librarian("alice", tasks={"reflect": False, "crystallise": False})
    lib = registry.get_librarian("alice")
    assert lib["tasks"]["reflect"] is False
    assert lib["tasks"]["crystallise"] is False
    # Other tasks untouched
    assert lib["tasks"]["fact_extraction"] is True


def test_set_librarian_unknown_task_rejected(registry):
    registry.register_agent("alice")
    with pytest.raises(ValueError):
        registry.set_librarian("alice", tasks={"hallucinate_more": True})


def test_is_task_enabled_master_off_overrides_per_task(registry):
    registry.register_agent("alice")
    # Per-task is on by default but master is off → must be False
    registry.set_librarian("alice", enabled=False)
    assert registry.is_task_enabled("alice", "fact_extraction") is False
    # Master back on, per-task off → False
    registry.set_librarian("alice", enabled=True, tasks={"fact_extraction": False})
    assert registry.is_task_enabled("alice", "fact_extraction") is False
    # Both on → True
    registry.set_librarian("alice", tasks={"fact_extraction": True})
    assert registry.is_task_enabled("alice", "fact_extraction") is True


def test_is_task_enabled_unknown_agent(registry):
    assert registry.is_task_enabled("nobody", "fact_extraction") is False


def test_is_task_enabled_unknown_task(registry):
    registry.register_agent("alice")
    assert registry.is_task_enabled("alice", "not_a_real_task") is False


def test_legacy_record_without_librarian_field(registry, tmp_path):
    # Simulate an older agents.json written before the librarian field
    # existed. Reading it should return the default config.
    legacy = {
        "agents": [
            {
                "name": "legacy-bob",
                "display_name": "Legacy Bob",
                "created_at": 1700000000,
                "last_ingest_at": 0,
                "total_chunks": 0,
            }
        ]
    }
    (tmp_path / "agents.json").write_text(json.dumps(legacy))
    lib = registry.get_librarian("legacy-bob")
    assert lib["enabled"] is True
    assert set(lib["tasks"].keys()) == set(LIBRARIAN_TASKS)


# --- fanout config ----------------------------------------------------------


def test_default_librarian_includes_fanout_block(registry):
    registry.register_agent("alice")
    lib = registry.get_librarian("alice")
    assert "fanout" in lib
    assert lib["fanout"]["default"] == "low"
    assert lib["fanout"]["auto_scale"] is True


def test_set_librarian_patches_fanout_level(registry):
    registry.register_agent("alice")
    lib = registry.set_librarian("alice", fanout="med")
    assert lib["fanout"]["default"] == "med"
    # Other fanout sub-key untouched
    assert lib["fanout"]["auto_scale"] is True
    # Persisted
    assert registry.get_librarian("alice")["fanout"]["default"] == "med"


def test_set_librarian_patches_fanout_auto_scale(registry):
    registry.register_agent("alice")
    lib = registry.set_librarian("alice", fanout_auto_scale=False)
    assert lib["fanout"]["auto_scale"] is False
    # Fanout level untouched
    assert lib["fanout"]["default"] == "low"
    # Persisted
    assert registry.get_librarian("alice")["fanout"]["auto_scale"] is False


def test_set_librarian_unknown_fanout_level_raises(registry):
    registry.register_agent("alice")
    with pytest.raises(ValueError, match="unknown fanout level"):
        registry.set_librarian("alice", fanout="ultra")


# --- effective_fanout -------------------------------------------------------


def test_effective_fanout_pi_worker_returns_low(registry):
    # Pi-class: no GPU, no turboquant — should stay at default (low = K=3)
    registry.register_agent("alice")
    k = registry.effective_fanout("alice", worker_capabilities={"gpu_vram_gb": 0, "turboquant": False})
    assert k == FANOUT_LEVELS["low"]
    assert k == 3


def test_effective_fanout_no_caps_returns_low(registry):
    # No caps at all — should stay at default (low = K=3)
    registry.register_agent("alice")
    k = registry.effective_fanout("alice", worker_capabilities=None)
    assert k == FANOUT_LEVELS["low"]


def test_effective_fanout_gpu_worker_bumps_tier(registry):
    # GPU worker with TurboQuant + ≥12 GB VRAM: low → med (K=10)
    registry.register_agent("alice")
    k = registry.effective_fanout("alice", worker_capabilities={"gpu_vram_gb": 12, "turboquant": True})
    assert k == FANOUT_LEVELS["med"]
    assert k == 10


def test_effective_fanout_auto_scale_off_no_bump(registry):
    # Even with a capable GPU worker, auto_scale=False keeps the configured level
    registry.register_agent("alice")
    registry.set_librarian("alice", fanout_auto_scale=False)
    k = registry.effective_fanout("alice", worker_capabilities={"gpu_vram_gb": 16, "turboquant": True})
    assert k == FANOUT_LEVELS["low"]
    assert k == 3


def test_effective_fanout_high_baseline_no_over_scale(registry):
    # high + GPU worker should not exceed high (K=20)
    registry.register_agent("alice")
    registry.set_librarian("alice", fanout="high")
    k = registry.effective_fanout("alice", worker_capabilities={"gpu_vram_gb": 24, "turboquant": True})
    assert k == FANOUT_LEVELS["high"]
    assert k == 20


def test_legacy_record_without_fanout_defaults_to_low(registry, tmp_path):
    # Librarian record that predates the fanout key should auto-populate it.
    legacy = {
        "agents": [
            {
                "name": "old-agent",
                "display_name": "Old Agent",
                "created_at": 1700000000,
                "last_ingest_at": 0,
                "total_chunks": 0,
                "librarian": {
                    "enabled": True,
                    "model": None,
                    "tasks": {t: True for t in LIBRARIAN_TASKS},
                    # no "fanout" key — simulates a record saved before this feature
                },
            }
        ]
    }
    (tmp_path / "agents.json").write_text(json.dumps(legacy))
    lib = registry.get_librarian("old-agent")
    assert "fanout" in lib
    assert lib["fanout"]["default"] == "low"
    assert lib["fanout"]["auto_scale"] is True
    # effective_fanout should still resolve correctly
    k = registry.effective_fanout("old-agent")
    assert k == FANOUT_LEVELS["low"]


# ---------------------------------------------------------------------------
# Gate wiring: process_conversation_turn (fact_extraction)
# ---------------------------------------------------------------------------


def test_fact_extraction_gate_disabled_skips_llm(registry, tmp_path):
    """fact_extraction=False → LLM call is not made; falls back to regex."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")
    registry.set_librarian("alice", tasks={"fact_extraction": False})

    # Patch is_task_enabled to use our tmp registry so it sees "alice"
    import taosmd.memory_extractor as me

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        spy = AsyncMock(return_value=[])
        with patch.object(me, "extract_facts_with_llm", spy):
            # We need a minimal KG stub with add_triple_with_contradiction_check
            kg_stub = AsyncMock()
            kg_stub.add_triple_with_contradiction_check = AsyncMock(
                return_value={"triple_id": "t1", "contradictions_resolved": 0}
            )
            asyncio.run(
                me.process_conversation_turn(
                    "Alice uses Postgres.",
                    agent_name="alice",
                    kg=kg_stub,
                    llm_url="http://fake:11434",
                    http_client=AsyncMock(),
                    use_llm=True,
                )
            )
    spy.assert_not_called()


def test_fact_extraction_gate_enabled_calls_llm(registry, tmp_path):
    """fact_extraction=True (default) → LLM call is attempted."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")
    # Default: fact_extraction is True

    import taosmd.memory_extractor as me

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        spy = AsyncMock(return_value=[])
        with patch.object(me, "extract_facts_with_llm", spy):
            kg_stub = AsyncMock()
            kg_stub.add_triple_with_contradiction_check = AsyncMock(
                return_value={"triple_id": "t1", "contradictions_resolved": 0}
            )
            asyncio.run(
                me.process_conversation_turn(
                    "Alice uses Postgres.",
                    agent_name="alice",
                    kg=kg_stub,
                    llm_url="http://fake:11434",
                    http_client=AsyncMock(),
                    use_llm=True,
                )
            )
    spy.assert_called_once()


def test_fact_extraction_reads_registry_from_passed_data_dir(tmp_path):
    """process_conversation_turn must resolve fact_extraction from the passed
    data_dir, not the canonical registry, so an agent registered only in the
    passed dir still gets LLM extraction. Mutating the data_dir pass-through
    away makes the gate read the canonical dir, miss the agent, and skip the
    LLM call."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd.memory_extractor as me
    from taosmd import agents

    data_dir = tmp_path / "served"
    data_dir.mkdir()
    agents.register_agent("alice", data_dir=str(data_dir))  # fact_extraction ON

    spy = AsyncMock(return_value=[])
    with patch.object(me, "extract_facts_with_llm", spy):
        kg_stub = AsyncMock()
        kg_stub.add_triple_with_contradiction_check = AsyncMock(
            return_value={"triple_id": "t1", "contradictions_resolved": 0}
        )
        asyncio.run(
            me.process_conversation_turn(
                "Alice uses Postgres.",
                agent_name="alice",
                kg=kg_stub,
                data_dir=str(data_dir),
                llm_url="http://fake:11434",
                http_client=AsyncMock(),
                use_llm=True,
            )
        )
    spy.assert_called_once()
    """agent_name=None → anonymous caller; LLM always runs regardless of registry."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd.memory_extractor as me

    # No agent registered at all — anonymous install
    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        spy = AsyncMock(return_value=[])
        with patch.object(me, "extract_facts_with_llm", spy):
            kg_stub = AsyncMock()
            kg_stub.add_triple_with_contradiction_check = AsyncMock(
                return_value={"triple_id": "t1", "contradictions_resolved": 0}
            )
            asyncio.run(
                me.process_conversation_turn(
                    "Alice uses Postgres.",
                    agent_name=None,
                    kg=kg_stub,
                    llm_url="http://fake:11434",
                    http_client=AsyncMock(),
                    use_llm=True,
                )
            )
    spy.assert_called_once()


# ---------------------------------------------------------------------------
# Gate wiring: CrystalStore.crystallize (crystallise)
# ---------------------------------------------------------------------------


def test_crystallize_gate_disabled_returns_skipped(registry, tmp_path):
    """crystallise=False → crystallize() returns early without LLM call."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")
    registry.set_librarian("alice", tasks={"crystallise": False})

    import taosmd.crystallize as cr

    turns = [{"role": "user", "content": "hello", "timestamp": 1000.0}]

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        cs = cr.CrystalStore(db_path=str(tmp_path / "crystals.db"))
        spy = AsyncMock(return_value=("narrative", [], [], []))
        with patch.object(cs, "_llm_crystallize", spy):
            result = asyncio.run(cs.init())
            result = asyncio.run(
                cs.crystallize(
                    session_id="s1",
                    turns=turns,
                    agent_name="alice",
                    llm_url="http://fake:11434",
                    model="test-model",
                )
            )
    assert result.get("skipped") is True
    spy.assert_not_called()


def test_crystallize_gate_enabled_calls_llm(registry, tmp_path):
    """crystallise=True (default) → _llm_crystallize is called."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")

    import taosmd.crystallize as cr

    turns = [{"role": "user", "content": "hello", "timestamp": 1000.0},
             {"role": "assistant", "content": "world", "timestamp": 1005.0}]

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        cs = cr.CrystalStore(db_path=str(tmp_path / "crystals.db"))
        spy = AsyncMock(return_value=("narrative", [], [], []))
        with patch.object(cs, "_llm_crystallize", spy):
            asyncio.run(cs.init())
            asyncio.run(
                cs.crystallize(
                    session_id="s1",
                    turns=turns,
                    agent_name="alice",
                    llm_url="http://fake:11434",
                    model="test-model",
                )
            )
    spy.assert_called_once()


def test_crystallize_gate_none_agent_runs_llm(registry, tmp_path):
    """agent_name=None → anonymous; _llm_crystallize always runs."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd.crystallize as cr

    turns = [{"role": "user", "content": "hello", "timestamp": 1000.0},
             {"role": "assistant", "content": "world", "timestamp": 1005.0}]

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        cs = cr.CrystalStore(db_path=str(tmp_path / "crystals.db"))
        spy = AsyncMock(return_value=("narrative", [], [], []))
        with patch.object(cs, "_llm_crystallize", spy):
            asyncio.run(cs.init())
            asyncio.run(
                cs.crystallize(
                    session_id="s1",
                    turns=turns,
                    agent_name=None,
                    llm_url="http://fake:11434",
                    model="test-model",
                )
            )
    spy.assert_called_once()


# ---------------------------------------------------------------------------
# Gate wiring: InsightStore.reflect (reflect)
# ---------------------------------------------------------------------------


def test_reflect_gate_disabled_returns_empty(registry, tmp_path):
    """reflect=False → InsightStore.reflect() returns [] without LLM call."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")
    registry.set_librarian("alice", tasks={"reflect": False})

    import taosmd.reflect as rf

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        store = rf.InsightStore(db_path=str(tmp_path / "insights.db"))
        kg_stub = AsyncMock()
        spy = AsyncMock(return_value=None)
        with patch.object(store, "_synthesize_cluster", spy):
            asyncio.run(store.init())
            result = asyncio.run(
                store.reflect(kg=kg_stub, agent_name="alice")
            )
    assert result == []
    spy.assert_not_called()


def test_reflect_gate_enabled_calls_synthesize(registry, tmp_path):
    """reflect=True (default) → _synthesize_cluster is called when there are clusters."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    registry.register_agent("alice")

    import taosmd.reflect as rf

    triples = [
        {"subject": "Alice", "predicate": "uses", "object": "Postgres", "id": "t1"},
        {"subject": "Alice", "predicate": "uses", "object": "Redis", "id": "t2"},
    ]

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        store = rf.InsightStore(db_path=str(tmp_path / "insights.db"))
        kg_stub = AsyncMock()
        kg_stub.timeline = AsyncMock(return_value=triples)
        spy = AsyncMock(return_value=None)
        with patch.object(store, "_synthesize_cluster", spy):
            asyncio.run(store.init())
            asyncio.run(
                store.reflect(kg=kg_stub, agent_name="alice")
            )
    spy.assert_called()


def test_reflect_gate_anonymous_always_runs(registry, tmp_path):
    """agent_name="" → anonymous; reflection always runs."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd.reflect as rf

    triples = [
        {"subject": "Alice", "predicate": "uses", "object": "Postgres", "id": "t1"},
        {"subject": "Alice", "predicate": "uses", "object": "Redis", "id": "t2"},
    ]

    with patch("taosmd.agents.is_task_enabled",
           side_effect=lambda name, task, data_dir=None: registry.is_task_enabled(name, task)):
        store = rf.InsightStore(db_path=str(tmp_path / "insights.db"))
        kg_stub = AsyncMock()
        kg_stub.timeline = AsyncMock(return_value=triples)
        spy = AsyncMock(return_value=None)
        with patch.object(store, "_synthesize_cluster", spy):
            asyncio.run(store.init())
            asyncio.run(
                store.reflect(kg=kg_stub, agent_name="")
            )
    spy.assert_called()


# ---------------------------------------------------------------------------
# End-to-end: served data_dir gates crystallise/reflect (the #731 defect)
# ---------------------------------------------------------------------------


def test_crystallize_and_reflect_use_served_data_dir(tmp_path, monkeypatch):
    """Ingest into a served dir, then crystallize/reflect with that data_dir:
    the agent must be resolved from the served registry, not the canonical
    HOME one, so neither task is skipped. Reproduces #731: before the fix,
    is_task_enabled read the default registry, could not find the agent, and
    the librarian gates flipped to disabled."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd
    import taosmd.config as config_mod
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("TAOSMD_DATA_DIR", raising=False)
    # A default-resolved fallback write must land in the throwaway HOME, not
    # the real one; this is what makes the assertion below non-vacuous.
    monkeypatch.setattr(
        config_mod, "_DEFAULT_DATA_DIR", str(home / ".taosmd"), raising=False
    )

    data_dir = tmp_path / "served"
    data_dir.mkdir()

    asyncio.run(
        taosmd.ingest(
            "hello world from the served install", agent="alice",
            data_dir=str(data_dir),
        )
    )

    agents_json = data_dir / "agents.json"
    assert agents_json.exists(), f"expected {agents_json} to exist"
    assert "alice" in agents_json.read_text(), "agent alice must be registered"

    turns = [
        {"role": "user", "content": "hello", "timestamp": 1000.0},
        {"role": "assistant", "content": "world", "timestamp": 1005.0},
    ]

    # --- crystallise -------------------------------------------------------
    cs = CrystalStore(db_path=str(data_dir / "crystals.db"))
    spy = AsyncMock(return_value=("narrative", [], [], []))
    with patch.object(cs, "_llm_crystallize", spy):
        asyncio.run(cs.init())
        result = asyncio.run(
            cs.crystallize(
                session_id="s1",
                turns=turns,
                agent_name="alice",
                data_dir=str(data_dir),
                llm_url="http://fake:11434",
                model="test-model",
            )
        )
    assert result.get("skipped") is not True, (
        f"crystallise must not be skipped for a served-dir agent, got {result!r}"
    )
    spy.assert_called_once()

    # --- reflect ----------------------------------------------------------
    store = InsightStore(db_path=str(data_dir / "insights.db"))
    kg_stub = AsyncMock()
    kg_stub.timeline = AsyncMock(return_value=[
        {"subject": "Alice", "predicate": "uses", "object": "Postgres", "id": "t1"},
        {"subject": "Alice", "predicate": "uses", "object": "Redis", "id": "t2"},
    ])
    spy = AsyncMock(return_value={"insight_text": "pattern", "confidence": 0.9})
    with patch.object(store, "_synthesize_cluster", spy):
        asyncio.run(store.init())
        result = asyncio.run(
            store.reflect(
                kg=kg_stub, agent_name="alice", data_dir=str(data_dir),
                llm_url="http://fake:11434", model="test-model",
            )
        )
    assert result != [], (
        f"reflect must not be skipped for a served-dir agent, got {result!r}"
    )
    spy.assert_called()


# --- #771: data_dir pass-through + upgrade -----------------------------------


def test_effective_fanout_module_level_respects_data_dir(tmp_path):
    """(a) Module-level effective_fanout must read the served registry."""
    from taosmd.agents import effective_fanout

    served = tmp_path / "served"
    served.mkdir()
    reg = AgentRegistry(served)
    reg.register_agent("bob")
    reg.set_librarian("bob", fanout="high")

    assert effective_fanout("bob", data_dir=str(served)) == 20


def test_retrieve_passes_data_dir_to_effective_fanout(tmp_path, monkeypatch):
    """(b) retrieval.retrieve must pass data_dir through to effective_fanout.

    Mutation: removing data_dir= from retrieval.py's effective_fanout call
    makes this test fail because the served registry's fanout is ignored.
    """
    import asyncio
    from taosmd import retrieval
    from taosmd import config as config_mod

    served = tmp_path / "served"
    default_dir = tmp_path / "default"
    served.mkdir()
    default_dir.mkdir()

    # Served registry: bob has high fanout (K=20).
    served_reg = AgentRegistry(served)
    served_reg.register_agent("bob")
    served_reg.set_librarian("bob", fanout="high")

    # Default registry has no bob / low fanout; isolate default resolution.
    monkeypatch.setattr(config_mod, "_resolve_data_dir", lambda d=None: str(default_dir) if d is None else str(d))

    class ManyHits:
        def __init__(self):
            self.calls = []

        async def search(self, query, *, limit=5, hybrid=True, fusion="boost",
                         project=None, search_agents=None):
            self.calls.append({"limit": limit})
            return [
                {"id": f"v{i}", "text": f"hit {i}", "similarity": 1 - i / 100,
                 "metadata": {}}
                for i in range(limit)
            ]

    vec = ManyHits()
    hits = asyncio.run(retrieval.retrieve(
        "q", sources={"vector": vec}, strategy="custom",
        memory_layers=["vector"], agent="bob", limit=5,
        data_dir=str(served),
    ))
    # effective_fanout for high is 20; fetch_limit = max(limit*3, result_limit)=60
    # so vector search limit should be 60, proving served registry was read.
    assert vec.calls, "vector source was not queried"
    assert vec.calls[0]["limit"] == 60
    assert len(hits) == 5


def test_upgrade_copies_default_registry_to_fresh_served_dir(tmp_path, monkeypatch, caplog):
    """(c) Upgrade: copy default-dir registry into fresh served dir once."""
    import json
    import logging
    import taosmd.agents as agents_mod
    from taosmd import config as config_mod
    from taosmd.agents import ensure_agent, AgentRegistry

    default_dir = tmp_path / "default"
    served_dir = tmp_path / "served"
    default_dir.mkdir()
    served_dir.mkdir()

    default_reg = AgentRegistry(default_dir)
    default_reg.register_agent("bob")
    default_reg.set_librarian("bob", tasks={"crystallise": False})

    monkeypatch.setenv("TAOSMD_TEST_ALLOW_REGISTRY_UPGRADE", "1")
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    monkeypatch.setattr(config_mod, "_resolve_data_dir",
                        lambda d=None: str(default_dir) if d is None else str(d))
    monkeypatch.setattr(AgentRegistry, "_default_registry_path",
                        lambda self: default_dir / "agents.json")

    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        rec = ensure_agent("bob", data_dir=str(served_dir))

    tasks = rec.get("librarian", {}).get("tasks", {})
    assert tasks.get("crystallise") is False

    # Default file unchanged.
    default_data = json.loads((default_dir / "agents.json").read_text())
    bob_default = [a for a in default_data["agents"] if a["name"] == "bob"][0]
    assert bob_default["librarian"]["tasks"]["crystallise"] is False

    # Served file created as a copy.
    assert (served_dir / "agents.json").exists()
    served_data = json.loads((served_dir / "agents.json").read_text())
    bob_served = [a for a in served_data["agents"] if a["name"] == "bob"][0]
    assert bob_served["librarian"]["tasks"]["crystallise"] is False

    # One INFO line naming both paths.
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert any(str(default_dir) in r.message and str(served_dir) in r.message for r in infos)


def test_upgrade_both_registries_present_served_wins(tmp_path, monkeypatch, caplog):
    """(d) Both registries exist: served wins, one WARNING is logged."""
    import logging
    import taosmd.agents as agents_mod
    from taosmd import config as config_mod
    from taosmd.agents import get_librarian, AgentRegistry

    default_dir = tmp_path / "default"
    served_dir = tmp_path / "served"
    default_dir.mkdir()
    served_dir.mkdir()

    default_reg = AgentRegistry(default_dir)
    default_reg.register_agent("bob")
    default_reg.set_librarian("bob", tasks={"crystallise": False})

    served_reg = AgentRegistry(served_dir)
    served_reg.register_agent("bob")
    served_reg.set_librarian("bob", tasks={"crystallise": True})

    monkeypatch.setenv("TAOSMD_TEST_ALLOW_REGISTRY_UPGRADE", "1")
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    monkeypatch.setattr(config_mod, "_resolve_data_dir",
                        lambda d=None: str(default_dir) if d is None else str(d))
    monkeypatch.setattr(AgentRegistry, "_default_registry_path",
                        lambda self: default_dir / "agents.json")

    with caplog.at_level(logging.WARNING, logger="taosmd.agents"):
        lib = get_librarian("bob", data_dir=str(served_dir))

    assert lib.get("tasks", {}).get("crystallise") is True
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(str(default_dir) in r.message and str(served_dir) in r.message for r in warnings)


def test_cli_agent_commands_use_data_dir(tmp_path):
    """(e) CLI edits the registry under --data-dir and prints the path."""
    import subprocess
    import sys
    import os
    import json

    served = tmp_path / "served"
    served.mkdir()
    env = os.environ.copy()
    env.pop("TAOSMD_DATA_DIR", None)
    # A child process is not covered by the in-process conftest fixture: give it
    # a HOME with no registry so the upgrade cannot copy a real one in.
    home = tmp_path / "home"
    home.mkdir()
    env["HOME"] = str(home)
    cmd = [sys.executable, "-m", "taosmd.cli", "--data-dir", str(served),
           "agent", "add", "bob"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert str(served) in r.stdout
    reg_path = served / "agents.json"
    assert reg_path.exists()
    data = json.loads(reg_path.read_text())
    assert any(a["name"] == "bob" for a in data["agents"])

    # librarian set also uses --data-dir and prints path
    cmd2 = [sys.executable, "-m", "taosmd.cli", "--data-dir", str(served),
            "librarian", "set", "bob", "--fanout", "high"]
    r2 = subprocess.run(cmd2, capture_output=True, text=True, env=env)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert str(served) in r2.stdout
    data2 = json.loads(reg_path.read_text())
    bob = [a for a in data2["agents"] if a["name"] == "bob"][0]
    assert bob["librarian"]["fanout"]["default"] == "high"
