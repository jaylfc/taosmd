import hashlib
import logging
import pathlib

import pytest

import taosmd.agents as agents_mod


def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    monkeypatch.setattr(
        agents_mod.AgentRegistry, "_default_registry_path",
        lambda self: home / ".taosmd" / "agents.json",
    )
    monkeypatch.setattr("taosmd.agents.Path.home", lambda: home, raising=False)
    return home


def test_a_ta_osmd_data_dir_no_arg_upgrade(tmp_path, monkeypatch, caplog):
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    default_reg = agents_mod.AgentRegistry(str(default_dir))
    default_reg.register_agent("bob")
    default_reg.set_librarian("bob", tasks={"crystallise": False})
    default_hash = hashlib.sha256((default_dir / "agents.json").read_bytes()).hexdigest()

    served_dir = tmp_path / "served"
    served_dir.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(served_dir))

    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()

    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        reg = agents_mod.AgentRegistry()

    rec = reg.get_agent("bob")
    assert rec["librarian"]["tasks"]["crystallise"] is False
    assert hashlib.sha256((default_dir / "agents.json").read_bytes()).hexdigest() == default_hash
    infos = [r for r in caplog.records if r.levelno == logging.INFO and "copied agent registry" in r.message]
    assert len(infos) == 1


def test_b_ta_osmd_data_dir_twice_one_info_zero_warnings(tmp_path, monkeypatch, caplog):
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    default_reg = agents_mod.AgentRegistry(str(default_dir))
    default_reg.register_agent("bob")
    default_reg.set_librarian("bob", tasks={"crystallise": False})

    served_dir = tmp_path / "served"
    served_dir.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(served_dir))

    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()

    with caplog.at_level(logging.DEBUG, logger="taosmd.agents"):
        agents_mod.AgentRegistry()
        agents_mod.AgentRegistry()

    infos = [r for r in caplog.records if r.levelno == logging.INFO and "copied agent registry" in r.message]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(infos) == 1
    assert len(warnings) == 0


def test_c_both_differ_one_warning_per_process(tmp_path, monkeypatch, caplog):
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    served_dir = tmp_path / "served"
    served_dir.mkdir()

    import taosmd.config as config_mod
    monkeypatch.setattr(config_mod, "_resolve_data_dir", lambda d=None: str(default_dir) if d is None else str(d))
    monkeypatch.setattr(agents_mod.AgentRegistry, "_default_registry_path", lambda self: default_dir / "agents.json")

    served_reg = agents_mod.AgentRegistry(str(served_dir))
    served_reg.register_agent("bob")
    served_reg.set_librarian("bob", tasks={"crystallise": True})

    default_reg = agents_mod.AgentRegistry(str(default_dir))
    default_reg.register_agent("bob")
    default_reg.set_librarian("bob", tasks={"crystallise": False})

    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()

    with caplog.at_level(logging.WARNING, logger="taosmd.agents"):
        agents_mod.AgentRegistry(str(served_dir))
        agents_mod.AgentRegistry(str(served_dir))
        agents_mod.AgentRegistry(str(served_dir))

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_d_no_pytest_current_test_reference():
    src = open("taosmd/agents.py").read()
    assert "PYTEST_CURRENT_TEST" not in src


def _default_with(home, text):
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    (default_dir / "agents.json").write_text(text)
    return default_dir / "agents.json"


@pytest.mark.parametrize("payload", ["[]", '"x"', "3"])
def test_default_registry_that_is_not_an_object_is_not_copied(tmp_path, monkeypatch, caplog, payload):
    home = _isolate_home(tmp_path, monkeypatch)
    default_reg = _default_with(home, payload)
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(served))
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        reg = agents_mod.AgentRegistry()
        assert reg.list_agents() == []
        agents_mod.AgentRegistry()  # a second construction stays quiet
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1
    assert str(default_reg) in warns[0].getMessage()
    assert not (served / "agents.json").exists()
    assert default_reg.read_text() == payload


def test_failed_replace_leaves_no_served_registry(tmp_path, monkeypatch, caplog):
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    default_reg = agents_mod.AgentRegistry(str(default_dir))
    default_reg.register_agent("bob")
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(served))
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()

    def boom(self, target):
        raise OSError(5, "disk went away")

    monkeypatch.setattr(pathlib.Path, "replace", boom)
    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        reg = agents_mod.AgentRegistry()
    monkeypatch.undo()
    assert not (served / "agents.json").exists()
    assert not (served / "agents.json.tmp").exists()
    assert reg is not None


def test_a_crash_mid_write_cannot_block_the_next_upgrade(tmp_path, monkeypatch):
    """The copy lands via tmp + replace, never by writing the served path directly."""
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    agents_mod.AgentRegistry(str(default_dir)).register_agent("bob")
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.setenv("TAOSMD_DATA_DIR", str(served))
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    seen = []
    real_write_text = pathlib.Path.write_text

    def spy(self, *a, **k):
        seen.append(self.name)
        return real_write_text(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "write_text", spy)
    agents_mod.AgentRegistry()
    assert "agents.json" not in seen
    assert "agents.json.tmp" in seen


def test_two_spellings_of_the_served_dir_warn_once(tmp_path, monkeypatch, caplog):
    home = _isolate_home(tmp_path, monkeypatch)
    served = tmp_path / "served"
    served.mkdir()
    agents_mod.AgentRegistry(str(served)).register_agent("alice")
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    agents_mod.AgentRegistry(str(default_dir)).register_agent("bob")
    link = tmp_path / "link"
    link.symlink_to(served, target_is_directory=True)
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        agents_mod.AgentRegistry(str(served))
        agents_mod.AgentRegistry(str(link))
        agents_mod.AgentRegistry(str(link) + "/")
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1


def test_suite_default_never_reads_a_real_home_registry(tmp_path, monkeypatch):
    """The suite-wide fixture keeps tests from copying a real ~/.taosmd registry.

    Product code no longer carries a pytest guard, so isolation lives in
    conftest: a test that does not opt in must not see a default-dir registry,
    even when HOME holds one.
    """
    home = tmp_path / "home"
    (home / ".taosmd").mkdir(parents=True)
    sentinel = home / ".taosmd" / "agents.json"
    sentinel.write_text('{"agents": [{"name": "SENTINEL"}]}')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    out = tmp_path / "out"
    out.mkdir()
    reg = agents_mod.AgentRegistry(str(out))
    assert not (out / "agents.json").exists()
    assert reg.list_agents() == []
    assert sentinel.read_text() == '{"agents": [{"name": "SENTINEL"}]}'


def test_the_real_default_path_is_what_the_upgrade_reads(tmp_path):
    """The suite-wide fixture replaces _default_registry_path, so run the
    unpatched code in a fresh interpreter whose HOME holds the old registry."""
    import json
    import os
    import subprocess
    import sys

    home = tmp_path / "home"
    (home / ".taosmd").mkdir(parents=True)
    old = home / ".taosmd" / "agents.json"
    old.write_text(json.dumps({"agents": [{"name": "bob", "librarian": {"enabled": False}}]}))
    served = tmp_path / "served"
    served.mkdir()
    repo = pathlib.Path(__file__).resolve().parent.parent
    env = {
        **os.environ,
        "HOME": str(home),
        "TAOSMD_DATA_DIR": str(served),
        "PYTHONPATH": str(repo),
    }
    out = subprocess.run(
        [sys.executable, "-c",
         "from taosmd.agents import AgentRegistry; print(AgentRegistry().get_agent('bob')['librarian']['enabled'])"],
        capture_output=True, text=True, env=env, cwd=str(tmp_path),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
    copied = json.loads((served / "agents.json").read_text())
    assert copied["migrated_from"] == str(old)
    assert json.loads(old.read_text()).get("migrated_from") is None


def test_identical_default_and_served_registries_do_not_warn(tmp_path, monkeypatch, caplog):
    """A user who copied the file by hand has nothing to be told."""
    home = _isolate_home(tmp_path, monkeypatch)
    default_dir = home / ".taosmd"
    default_dir.mkdir()
    agents_mod.AgentRegistry(str(default_dir)).register_agent("bob")
    served = tmp_path / "served"
    served.mkdir()
    (served / "agents.json").write_bytes((default_dir / "agents.json").read_bytes())
    agents_mod._upgrade_copied.clear()
    agents_mod._upgrade_warned.clear()
    with caplog.at_level(logging.INFO, logger="taosmd.agents"):
        agents_mod.AgentRegistry(str(served))
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []
