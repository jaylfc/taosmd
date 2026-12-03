"""The package version comes from the release tag when run from a git checkout.

pyproject.toml at a release tag still carries the stale committed version (the
real one is stamped only inside the publish build), so a deploy of a tag used
to report it. These tests use real throwaway git repositories.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

import taosmd

try:
    from taosmd import _release_rule
except ImportError:  # the rule module is what the fix adds
    _release_rule = None

PYPROJECT = '[project]\nname = "taosmd"\nversion = "0.4.1"\n'
GIT_ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True
    )
    return out.stdout.strip()


def _commit(repo: Path, n: int = 1) -> None:
    for _ in range(n):
        _git(repo, "commit", "-q", "--allow-empty", "-m", "c")


def _repo(tmp_path: Path, *, tag: bool = True, commits: int = 3) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "master")
    (repo / "pyproject.toml").write_text(PYPROJECT)
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "anchor")
    if tag:
        _git(repo, "tag", "v0.5.0")
    _commit(repo, commits)
    return repo


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(taosmd, "_GIT_VERSION_CACHE", {}, raising=False)
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", Path("/nonexistent/pyproject.toml"))


def _resolve(repo: Path) -> str:
    taosmd._PYPROJECT_PATH = repo / "pyproject.toml"
    return taosmd._resolve_version()


def test_checkout_with_anchor_reports_the_release_version(tmp_path):
    repo = _repo(tmp_path, commits=3)
    assert _resolve(repo) == "0.5.3"


def test_merge_counts_once_on_the_first_parent(tmp_path):
    repo = _repo(tmp_path, commits=1)
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, 4)
    _git(repo, "checkout", "-q", "master")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "side")
    assert _resolve(repo) == "0.5.2"


def test_no_anchor_tag_keeps_the_pyproject_value(tmp_path):
    repo = _repo(tmp_path, tag=False)
    assert _resolve(repo) == "0.4.1"


def test_no_git_on_path_keeps_the_pyproject_value(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert _resolve(repo) == "0.4.1"


def test_plain_archive_keeps_the_pyproject_value(tmp_path):
    repo = _repo(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "pyproject.toml").write_text(PYPROJECT)
    assert _resolve(plain) == "0.4.1"
    assert _resolve(repo) == "0.5.3"


def test_archive_unpacked_inside_another_repo_does_not_borrow_its_history(tmp_path):
    repo = _repo(tmp_path)
    inner = repo / "vendor" / "taosmd"
    inner.mkdir(parents=True)
    (inner / "pyproject.toml").write_text(PYPROJECT)
    assert _resolve(inner) == "0.4.1"


def test_shallow_clone_keeps_the_pyproject_value(tmp_path):
    repo = _repo(tmp_path, commits=3)
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(clone)],
        check=True, capture_output=True,
    )
    _git(clone, "fetch", "-q", "--tags", "--depth", "1", "origin")
    assert _git(clone, "rev-parse", "--is-shallow-repository") == "true"
    assert _resolve(clone) == "0.4.1"


def test_shallow_clone_with_the_tag_but_a_cut_first_parent_chain_is_not_trusted(tmp_path):
    """The anchor is reachable but the first-parent history is truncated, so a
    count taken from the clone would be too small."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "master")
    (repo / "pyproject.toml").write_text(PYPROJECT)
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-q", "-m", "r0")
    _commit(repo, 6)  # r1..r6 on master
    _git(repo, "checkout", "-q", "-b", "side", "HEAD~6")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "anchor")
    _git(repo, "tag", "v0.5.0")
    _git(repo, "checkout", "-q", "master")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "side")
    full = _resolve(repo)
    assert full == "0.5.7"  # the merge and r1..r6; r0 is under the anchor
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "3", "--no-single-branch", f"file://{repo}", str(clone)],
        check=True, capture_output=True,
    )
    assert _git(clone, "rev-parse", "--is-shallow-repository") == "true"
    assert _git(clone, "rev-parse", "--verify", "--quiet", "v0.5.0")  # anchor is present
    assert _resolve(clone) == "0.4.1"


def test_git_location_variables_in_the_environment_are_ignored(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    inner = tmp_path / "unpacked"
    (inner / ".git").mkdir(parents=True)  # not a usable repository
    (inner / "pyproject.toml").write_text(PYPROJECT)
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    assert _resolve(inner) == "0.4.1"


def test_installed_metadata_wins_when_no_pyproject_is_nearby(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    taosmd._PYPROJECT_PATH = repo / "missing" / "pyproject.toml"
    monkeypatch.setattr(taosmd.importlib.metadata, "version", lambda name: "9.8.7")
    assert taosmd._resolve_version() == "9.8.7"


def test_hanging_git_returns_within_the_timeout(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    fake = tmp_path / "bin"
    fake.mkdir()
    script = fake / "git"
    script.write_text("#!/bin/sh\nexec sleep 30\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    start = time.monotonic()
    assert _resolve(repo) == "0.4.1"
    assert time.monotonic() - start < 6


def test_result_is_cached_per_process(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    calls = []
    real = _release_rule._run

    def counting(*a, **k):
        calls.append(a)
        return real(*a, **k)

    monkeypatch.setattr(_release_rule, "_run", counting)
    assert _resolve(repo) == "0.5.3"
    n = len(calls)
    assert n > 0
    assert _resolve(repo) == "0.5.3"
    assert len(calls) == n


def test_script_and_package_share_one_rule(tmp_path):
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "release_version_t", root / "scripts" / "release_version.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    repo = _repo(tmp_path, commits=2)
    assert mod.compute_version(repo) == _release_rule.compute_version(repo) == "0.5.2"
    # one rule: the script holds no copy of its own
    assert "rev-list" not in (root / "scripts" / "release_version.py").read_text()


def test_script_runs_from_a_bare_checkout_without_importing_the_package(tmp_path):
    root = Path(__file__).resolve().parent.parent
    code = (
        "import runpy, sys;"
        f"runpy.run_path({str(root / 'scripts' / 'release_version.py')!r}, run_name='lib');"
        "print('taosmd' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=tmp_path
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_dir_with_a_stub_dot_git_inside_another_repo_does_not_borrow_its_history(tmp_path):
    repo = _repo(tmp_path)
    inner = repo / "vendor" / "taosmd"
    (inner / ".git").mkdir(parents=True)
    (inner / "pyproject.toml").write_text(PYPROJECT)
    assert _resolve(inner) == "0.4.1"


def test_plain_directory_never_spawns_git(tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "pyproject.toml").write_text(PYPROJECT)
    calls = []
    monkeypatch.setattr(_release_rule, "_run", lambda *a, **k: calls.append(a))
    assert _resolve(plain) == "0.4.1"
    assert calls == []
