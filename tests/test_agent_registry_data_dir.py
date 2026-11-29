"""Agent registry data-dir resolution.

The registry must live in the SAME data dir as every other store. Before this
fix, AgentRegistry defaulted to CWD-relative "data" while the service layer
resolved None to TAOSMD_DATA_DIR / ~/.taosmd, so auto-registration on
ingest/search and per-agent generator profiles landed in a split-brain
$CWD/data/agents.json that nothing else read.

Pinned here:
  - default (None) resolves through the canonical resolver (env respected)
  - explicit data_dir args are honored verbatim (tests pass tmp dirs)
  - a legacy ./data/agents.json triggers a WARNING telling the user to move
    it, and is never auto-moved
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from taosmd import agents
from taosmd import cli
from taosmd.agents import AgentRegistry


def test_default_resolves_env_data_dir(monkeypatch, tmp_path):
    real = tmp_path / "real-data"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))
    monkeypatch.chdir(tmp_path)

    reg = AgentRegistry()
    assert reg.registry_path == real / "agents.json"

    reg.register_agent("alpha")
    assert (real / "agents.json").exists()
    assert not (tmp_path / "data").exists(), "CWD-relative ./data must not be created"


def test_default_resolves_home_when_no_env(monkeypatch):
    monkeypatch.delenv("TAOSMD_DATA_DIR", raising=False)
    reg = AgentRegistry()  # construction only; no writes against the real home
    assert reg.registry_path == Path(os.path.expanduser("~/.taosmd")) / "agents.json"


def test_explicit_data_dir_honored(monkeypatch, tmp_path):
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(tmp_path / "elsewhere"))
    reg = AgentRegistry(tmp_path / "explicit")
    assert reg.registry_path == tmp_path / "explicit" / "agents.json"

    reg.register_agent("beta")
    assert (tmp_path / "explicit" / "agents.json").exists()
    assert not (tmp_path / "elsewhere").exists()


def test_module_wrappers_resolve_canonically(monkeypatch, tmp_path):
    real = tmp_path / "real-data"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))
    monkeypatch.chdir(tmp_path)

    agents.ensure_agent("gamma")
    assert (real / "agents.json").exists()
    assert agents.agent_exists("gamma")
    assert not (tmp_path / "data").exists()


def test_legacy_data_dir_warning_fires_even_when_canonical_exists(monkeypatch, tmp_path, caplog):
    """The stranded legacy file matters whether or not the canonical registry exists."""
    monkeypatch.setattr(agents, "_legacy_registry_warned", False)
    real = tmp_path / "real-data"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))
    monkeypatch.chdir(tmp_path)

    legacy = tmp_path / "data"
    legacy.mkdir()
    (legacy / "agents.json").write_text('{"agents": []}')
    # Canonical registry ALSO exists: the warning must still fire (a
    # missing-canonical-only check would go permanently silent seconds
    # after the first write while the stranded file lives on).
    real.mkdir()
    (real / "agents.json").write_text('{"agents": []}')

    with caplog.at_level(logging.WARNING, logger="taosmd.agents"):
        AgentRegistry()

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("agents.json" in m for m in warnings), (
        "expected a WARNING pointing at the legacy ./data/agents.json"
    )
    # Never auto-moved: both files untouched.
    assert (legacy / "agents.json").read_text() == '{"agents": []}'
    assert (real / "agents.json").read_text() == '{"agents": []}'


def test_legacy_data_dir_warning_once_per_process(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(agents, "_legacy_registry_warned", False)
    real = tmp_path / "real-data"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))
    monkeypatch.chdir(tmp_path)

    legacy = tmp_path / "data"
    legacy.mkdir()
    (legacy / "agents.json").write_text('{"agents": []}')

    with caplog.at_level(logging.WARNING, logger="taosmd.agents"):
        AgentRegistry()
        # Repeated constructions and module-wrapper calls (each of which
        # builds a fresh registry) must not re-warn within this process.
        AgentRegistry().list_agents()
        agents.agent_exists("nobody")

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, (
        f"expected exactly one legacy warning per process, got {len(warnings)}"
    )
    # Legacy file untouched.
    assert (legacy / "agents.json").exists()


def test_no_legacy_warning_for_explicit_data_dir(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(agents, "_legacy_registry_warned", False)
    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "data"
    legacy.mkdir()
    (legacy / "agents.json").write_text('{"agents": []}')

    reg = AgentRegistry(tmp_path / "explicit")
    with caplog.at_level(logging.WARNING, logger="taosmd.agents"):
        reg.list_agents()

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
        "an explicit data_dir (tests, non-default installs) must not warn"
    )


def test_cli_default_data_dir_resolves_canonically(monkeypatch, tmp_path, capsys):
    """`taosmd agent list` without --data-dir reads the canonical dir, not ./data."""
    real = tmp_path / "real-data"
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(real))
    monkeypatch.chdir(tmp_path)

    AgentRegistry(real).register_agent("delta")

    rc = cli.main(["agent", "list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "delta" in out
    assert not (tmp_path / "data").exists()


def test_cli_explicit_data_dir_still_honored(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(tmp_path / "elsewhere"))
    explicit = tmp_path / "explicit"
    AgentRegistry(explicit).register_agent("epsilon")

    rc = cli.main(["--data-dir", str(explicit), "agent", "list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "epsilon" in out


def test_crystallize_and_reflect_read_served_data_dir(tmp_path, monkeypatch):
    """Ingest into a served dir; crystallize/reflect with that data_dir must not gate off.

    Regression for #731: ingest registers the agent only in the served data
    dir. ``CrystalStore.crystallize`` and ``InsightStore.reflect`` gate on the
    agent's librarian config, so they must read the agent registry from that
    same dir. With ``data_dir`` omitted they read the default registry, where
    the agent is unknown, and every librarian task reads as disabled.
    """
    import asyncio
    from unittest.mock import AsyncMock, patch

    import taosmd
    from taosmd import api as taosmd_api
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore
    from taosmd.agents import is_task_enabled

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("TAOSMD_DATA_DIR", raising=False)
    # Point the default resolver at the throwaway dir so a no-data_dir read
    # lands there (and finds no agent), not at the real ~/.taosmd.
    monkeypatch.setattr("taosmd.config._DEFAULT_DATA_DIR", str(home / ".taosmd"))

    data_dir = tmp_path / "served"
    data_dir.mkdir()

    stores = asyncio.run(taosmd_api._ensure_stores(str(data_dir)))

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        return [0.1] * 8

    stores["vector"].embed = _fake_embed  # type: ignore[assignment]

    asyncio.run(taosmd.ingest("hello world", agent="svc-agent", data_dir=str(data_dir)))

    # Without data_dir the default registry knows nothing about the agent:
    # every librarian task reads as disabled there.
    assert is_task_enabled("svc-agent", "crystallise") is False
    assert is_task_enabled("svc-agent", "reflect") is False

    turns = [
        {"role": "user", "content": "hello", "timestamp": 1000.0},
        {"role": "assistant", "content": "world", "timestamp": 1005.0},
    ]

    insight = {
        "id": "i1",
        "insight": "x",
        "confidence": 0.5,
        "reinforced": False,
        "cluster": "uses",
    }

    async def _run() -> tuple[dict, list[dict], AsyncMock]:
        cs = CrystalStore(db_path=str(tmp_path / "crystals.db"))
        await cs.init()
        try:
            result = await cs.crystallize(
                session_id="s1",
                turns=turns,
                agent_name="svc-agent",
                llm_url="http://fake:11434",
                model="test-model",
                data_dir=str(data_dir),
            )
        finally:
            await cs.close()

        kg_stub = AsyncMock()
        kg_stub.timeline = AsyncMock(
            return_value=[
                {"subject": "Alice", "predicate": "uses", "object": "Postgres", "id": "t1"},
                {"subject": "Alice", "predicate": "uses", "object": "Redis", "id": "t2"},
            ]
        )
        store = InsightStore(db_path=str(tmp_path / "insights.db"))
        await store.init()
        try:
            with patch.object(
                store, "_synthesize_cluster", AsyncMock(return_value=insight)
            ) as spy:
                reflected = await store.reflect(
                    kg=kg_stub, agent_name="svc-agent", data_dir=str(data_dir)
                )
        finally:
            await store.close()

        return result, reflected, spy

    result, reflected, spy = asyncio.run(_run())

    # The gate must see the agent in the served dir and run, not skip.
    assert result.get("skipped") is not True, result
    assert "id" in result
    # Reflect must not short-circuit to []: the cluster synthesizer ran.
    assert spy.await_count >= 1
    assert reflected == [insight]

    for store in (stores.get("archive"), stores.get("vector"), stores.get("kg")):
        if store and hasattr(store, "close"):
            asyncio.run(store.close())
    taosmd_api._stores_cache.pop(str(data_dir), None)
