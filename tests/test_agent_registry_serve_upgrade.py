"""The registry upgrade through the real serve path.

The live service sets BOTH --serve-data-dir and TAOSMD_DATA_DIR to the same
directory. Requests go through make_server (the handler serve() runs) so every
AgentRegistry the server builds is the real one: no direct constructor calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading

import pytest

import taosmd.agents as agents_mod
from taosmd import api as taosmd_api
from taosmd import http_server
from tests.test_http_server import _patch_embedder, _post


def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.setattr(
        agents_mod.AgentRegistry, "_default_registry_path",
        lambda self: home / ".taosmd" / "agents.json",
    )
    return home


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pin_recipe(reg) -> None:
    """Mark the agent as already having an applied recipe.

    The first ingest or search of an agent with no applied recipe applies one,
    and that replaces the librarian block (a separate behaviour from the
    upgrade). Pinning it keeps these tests about the upgrade only.
    """
    reg.set_agent_recipe_config("bob", recipe_id="fast-8b", retrieval_config={"strategy": "thorough"})


def _default_registry(home) -> "object":
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    reg = agents_mod.AgentRegistry(str(default_dir))
    reg.register_agent("bob")
    reg.set_librarian("bob", tasks={"crystallise": False})
    _pin_recipe(reg)
    return default_dir / "agents.json"


def _serve_and_hit(flag_dir: str, env_dir: str, monkeypatch, agent="bob", ingest=True):
    """Run the real server with both settings and send a few requests."""
    monkeypatch.setenv("TAOSMD_DATA_DIR", env_dir)
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=flag_dir)
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(flag_dir))
    _patch_embedder(stores)
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://{host}:{port}"
        for i in range(2 if ingest else 0):
            status, body = _post(f"{base}/ingest", {"text": f"hello {i}", "agent": agent})
            assert status == 200, body
        status, body = _post(f"{base}/search", {"query": "hello 0", "agent": agent})
        assert status == 200, body
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        for s in list(taosmd_api._stores_cache.values()):
            for store in (s.get("archive"), s.get("vector"), s.get("kg")):
                if store and hasattr(store, "close"):
                    try:
                        httpd.service_loop.run(store.close())
                    except Exception:
                        pass
        httpd.service_loop.close()


def _spellings(tmp_path, kind):
    served = tmp_path / "served"
    served.mkdir()
    if kind == "same":
        return str(served), str(served)
    if kind == "trailing-slash":
        return str(served), str(served) + "/"
    if kind == "trailing-slash-flag":
        return str(served) + "/", str(served)
    if kind == "symlink-flag":
        link = tmp_path / "link"
        link.symlink_to(served, target_is_directory=True)
        return str(link), str(served)
    if kind == "symlink-env":
        link = tmp_path / "link"
        link.symlink_to(served, target_is_directory=True)
        return str(served), str(link)
    raise AssertionError(kind)


KINDS = ["same", "trailing-slash", "trailing-slash-flag", "symlink-flag", "symlink-env"]


@pytest.mark.parametrize("kind", KINDS)
def test_serve_with_both_settings_upgrades_once_and_keeps_settings(
    tmp_path, monkeypatch, caplog, kind
):
    home = _isolate_home(tmp_path, monkeypatch)
    default_reg = _default_registry(home)
    default_hash = _sha(default_reg)
    flag, env = _spellings(tmp_path, kind)

    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        _serve_and_hit(flag, env, monkeypatch)

    served_reg = tmp_path / "served" / "agents.json"
    data = json.loads(served_reg.read_text())
    bob = [a for a in data["agents"] if a["name"] == "bob"]
    assert len(bob) == 1
    assert bob[0]["librarian"]["tasks"]["crystallise"] is False
    assert _sha(default_reg) == default_hash
    infos = [r for r in caplog.records if r.levelno == logging.INFO and "copied agent registry" in r.message]
    warns = [r for r in caplog.records if r.levelno >= logging.WARNING and r.name == "taosmd.agents"]
    assert len(infos) == 1, [r.message for r in caplog.records]
    assert warns == []


@pytest.mark.parametrize("kind", KINDS)
def test_serve_with_an_existing_served_registry_leaves_it_untouched(
    tmp_path, monkeypatch, caplog, kind
):
    home = _isolate_home(tmp_path, monkeypatch)
    flag, env = _spellings(tmp_path, kind)
    served_reg = tmp_path / "served" / "agents.json"
    # The served registry exists first, so it is never a migrated copy.
    existing = agents_mod.AgentRegistry(str(tmp_path / "served"))
    existing.register_agent("bob")
    _pin_recipe(existing)
    _default_registry(home)
    before = _sha(served_reg)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        _serve_and_hit(flag, env, monkeypatch, ingest=False)

    assert _sha(served_reg) == before
    warns = [r for r in caplog.records if r.levelno >= logging.WARNING and r.name == "taosmd.agents"]
    infos = [r for r in caplog.records if "copied agent registry" in r.message]
    assert infos == []
    assert len(warns) <= 1, [r.message for r in warns]
