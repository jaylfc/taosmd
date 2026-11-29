import hashlib
import logging

import taosmd.agents as agents_mod


def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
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
