"""Shared helpers for the archive sealing tests.

Nothing here depends on hardware, ranking or hash(): only the filesystem, the
cryptography package and the archive itself.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TOKEN = "sk-ant-api03-" + "A" * 40
TOKEN2 = "ghp_" + "Z" * 40


class _Missing:
    """Stands in for taosmd.keywrap when it does not exist, so tests FAIL rather than error."""

    def __getattr__(self, name):
        raise AttributeError(f"taosmd.keywrap is missing (wanted {name})")


def keywrap_module():
    try:
        return importlib.import_module("taosmd.keywrap")
    except ImportError:
        return _Missing()


class Crash(BaseException):
    """Stands in for a process dying at a named point."""


def crash_at(monkeypatch, kw, point: str, nth: int = 1) -> dict:
    seen = {"n": 0, "points": []}

    def hook(name: str) -> None:
        seen["points"].append(name)
        if name == point:
            seen["n"] += 1
            if seen["n"] == nth:
                raise Crash(name)

    monkeypatch.setattr(kw, "_crash_hook", hook)
    return seen


def files_containing(root: Path, needle: str) -> list[str]:
    """Every file under root (sqlite db, -wal, -shm, spool, wraps, logs) holding needle."""
    raw = needle.encode()
    hits = []
    for p in Path(root).rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                if raw in p.read_bytes():
                    hits.append(str(p))
            except OSError:
                pass
    return hits


def run_py(code: str, *args: str, home: Path, env_extra: dict | None = None, timeout: int = 120):
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["TAOSMD_DATA_DIR"] = str(home / "data")
    if env_extra:
        env.update(env_extra)
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def jsonl_lines(archive_dir: Path) -> list[str]:
    out = []
    for p in sorted(Path(archive_dir).rglob("*.jsonl")):
        out.extend(line for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return out


def last_record(archive_dir: Path) -> dict:
    return json.loads(jsonl_lines(archive_dir)[-1])
