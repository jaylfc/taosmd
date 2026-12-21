"""Tests run against a throwaway home, and the guard reports the ones that do not.

The guard is always pointed at a directory under ``tmp_path`` here: nothing in
this file touches the real ``~/.taosmd``.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _under(path, root: Path) -> bool:
    return Path(path).is_relative_to(root)


# --- the redirect -------------------------------------------------------------


def test_home_and_xdg_dirs_are_under_tmp_path(tmp_path):
    assert _under(os.path.expanduser("~"), tmp_path)
    assert _under(Path.home(), tmp_path)
    for name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "TAOSMD_DATA_DIR"):
        assert _under(os.environ[name], tmp_path), name


@pytest.mark.parametrize("module_name", ["api", "config"])
def test_default_data_dir_is_under_tmp_path(module_name, tmp_path, monkeypatch):
    import importlib

    module = importlib.import_module(f"taosmd.{module_name}")
    monkeypatch.delenv("TAOSMD_DATA_DIR")
    assert _under(module._resolve_data_dir(None), tmp_path)


def test_auto_setup_default_data_dir_is_under_tmp_path(tmp_path):
    from taosmd import auto_setup

    assert _under(auto_setup.DEFAULT_DATA_DIR, tmp_path)
    assert _under(auto_setup.setup.__defaults__[0], tmp_path)


def test_default_agent_registry_is_under_tmp_path(tmp_path, monkeypatch):
    from taosmd.agents import AgentRegistry

    monkeypatch.delenv("TAOSMD_DATA_DIR")
    assert _under(AgentRegistry().registry_path, tmp_path)


# --- the guard ----------------------------------------------------------------


@pytest.fixture
def watched(tmp_path):
    """A stand-in for the real data dir, with one existing file, under watch."""
    root = tmp_path / "stand-in-home" / ".taosmd"
    root.mkdir(parents=True)
    (root / "agents.json").write_text("{}")
    guard = conftest.RealHomeWriteGuard(root)
    conftest._ACTIVE_GUARDS.append(guard)
    yield root, guard
    conftest._ACTIVE_GUARDS.remove(guard)


def _events(guard) -> set[str]:
    return {line.split()[0] for line in guard.violations}


def _sqlite(database, **kwargs) -> None:
    sqlite3.connect(database, **kwargs).close()


def _replace_from_outside(root: Path) -> None:
    source = root.parent / "new.json"
    source.write_text("{}")
    os.replace(source, root / "agents.json")


@pytest.mark.parametrize(
    ("event", "write"),
    [
        ("open", lambda root: (root / "new").write_text("x")),
        ("open", lambda root: (root / "agents.json").open("a").close()),
        ("open", lambda root: os.close(os.open(root / "new", os.O_WRONLY | os.O_CREAT))),
        ("os.mkdir", lambda root: (root / "sub").mkdir()),
        ("os.rename", _replace_from_outside),
        ("os.remove", lambda root: (root / "agents.json").unlink()),
        ("os.utime", lambda root: os.utime(root / "agents.json")),
        ("shutil.rmtree", lambda root: shutil.rmtree(root)),
        ("sqlite3.connect", lambda root: _sqlite(root / "kg.db")),
        ("sqlite3.connect", lambda root: _sqlite(f"file:{root}/kg.db", uri=True)),
    ],
    ids=[
        "create", "append", "os-open", "mkdir", "replace", "unlink", "utime",
        "rmtree", "sqlite", "sqlite-uri",
    ],
)
def test_guard_reports_a_write(watched, event, write):
    root, guard = watched
    write(root)
    assert event in _events(guard), guard.violations


def test_guard_ignores_reads_noops_and_other_dirs(watched, tmp_path):
    root, guard = watched
    (root / "agents.json").read_text()
    os.listdir(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "missing").unlink(missing_ok=True)
    (tmp_path / "elsewhere").write_text("x")
    (root.parent / ".taosmd-sibling").write_text("x")
    _sqlite(":memory:")
    with pytest.raises(sqlite3.OperationalError):
        _sqlite(f"file:{root}/absent.db?mode=ro", uri=True)
    assert guard.violations == []


def test_guard_ignores_writes_by_other_processes(watched):
    """A live service writing to the real data dir must not fail the session."""
    root, guard = watched
    subprocess.run(
        [sys.executable, "-c", "import sys; open(sys.argv[1], 'w').close()",
         str(root / "from-another-process")],
        check=True,
    )
    assert (root / "from-another-process").exists()
    assert guard.violations == []


def test_guard_with_an_absent_root_reports_only_its_creation(tmp_path):
    root = tmp_path / "no-such-home" / ".taosmd"
    guard = conftest.RealHomeWriteGuard(root)
    conftest._ACTIVE_GUARDS.append(guard)
    try:
        assert not root.exists()
        (root / "x").unlink(missing_ok=True)
        assert guard.violations == []
        root.mkdir(parents=True)
    finally:
        conftest._ACTIVE_GUARDS.remove(guard)
    assert _events(guard) == {"os.mkdir"}


@pytest.mark.parametrize(
    ("target", "returncode"), [("home/.taosmd/leak", 1), ("elsewhere", 0)],
)
def test_session_fails_when_a_test_writes_to_the_real_home(tmp_path, target, returncode):
    """End to end, in a child pytest whose "real" home is a tmp directory."""
    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / "home" / ".taosmd").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "tests" / "conftest.py", project / "conftest.py")
    (project / "pytest.ini").write_text("[pytest]\n")
    (project / "test_child.py").write_text(
        "def test_writes():\n"
        f"    open({str(tmp_path / target)!r}, 'w').close()\n"
    )
    env = dict(os.environ, HOME=str(tmp_path / "home"), PYTHONPATH=str(REPO_ROOT))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=project, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == returncode, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert ("tests wrote to the real ~/.taosmd" in result.stdout) is bool(returncode)
