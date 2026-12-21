"""Shared pytest fixtures for the taosmd test suite.

Network guard: on a GPU/Metal host the fresh-install recipe fallback is
``maxsim-rerank-9b``, whose bge-v2-m3 reranker is absent. An un-mocked
``api.search()`` would therefore spawn a real HuggingFace download thread.

The autouse fixture below neutralises the single network entry point,
``recipes._fetch_reranker_onnx``, for every test, so the suite never performs
network IO. ``ensure_reranker_model`` keeps its real logic, so the Task 9 tests
that exercise it (and patch ``_fetch_reranker_onnx`` themselves) still work; any
un-mocked ``api.search()`` degrade path that spawns a download thread now hits
the no-op fetch instead of HuggingFace. Per-test ``monkeypatch.setattr`` calls
run after this autouse fixture, so any test that patches these symbols
explicitly still wins.

Home isolation: every test gets its own HOME and data dir under ``tmp_path``,
and an audit hook fails the session if the test process writes under the real
``~/.taosmd`` anyway. See :class:`RealHomeWriteGuard` for what it cannot see.
"""
from __future__ import annotations

import functools
import json
import os
import site
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

# Resolved once, before any fixture redirects HOME.
_REAL_HOME = Path(os.path.expanduser("~"))


def _pin_read_only_inputs() -> None:
    """Keep caches, user site-packages and installed models findable.

    These are inputs to the tests. Without pinning them, redirecting HOME would
    turn an installed model into a skip or a fresh download.
    """
    for name in ("TAOSMD_DIR", "HF_HOME"):
        if os.environ.get(name):
            os.environ[name] = os.path.expanduser(os.environ[name])
    os.environ.setdefault("XDG_CACHE_HOME", str(_REAL_HOME / ".cache"))
    os.environ.setdefault("PYTHONUSERBASE", site.getuserbase())
    if (_REAL_HOME / "taosmd" / "models").is_dir():
        os.environ.setdefault("TAOSMD_DIR", str(_REAL_HOME / "taosmd"))


_pin_read_only_inputs()

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# Events that change something only if their first path already exists.
_NEEDS_EXISTING = frozenset({
    "os.remove", "os.rmdir", "os.rename", "os.truncate", "os.chmod",
    "os.chown", "os.utime", "shutil.rmtree",
})
_WATCHED_EVENTS = _NEEDS_EXISTING | {
    "open", "os.mkdir", "os.symlink", "os.link", "sqlite3.connect",
}


def _written_paths(event: str, args: tuple) -> list:
    """The ``(path, dir_fd)`` pairs an audit event is about to write to."""
    if event == "open":
        path, _mode, flags = args
        return [(path, None)] if flags & _WRITE_FLAGS else []
    if event == "os.rename":
        return [(args[0], args[2]), (args[1], args[3])]
    if event == "os.link":
        return [(args[1], args[3])]
    if event == "os.symlink":
        return [(args[1], args[2])]
    if event == "sqlite3.connect":
        database = os.fsdecode(args[0])
        if database.startswith("file:"):
            uri = urllib.parse.urlsplit(database)
            query = urllib.parse.parse_qs(uri.query)
            if query.get("mode") in (["ro"], ["memory"]) or query.get("immutable") == ["1"]:
                return []
            database = urllib.parse.unquote(uri.path)
        return [] if database in ("", ":memory:") else [(database, None)]
    if event == "os.truncate":
        return [(args[0], None)]
    if event == "shutil.rmtree":  # (path,) before 3.11, then (path, dir_fd)
        return [(args[0], args[1] if len(args) > 1 else None)]
    # os.mkdir, os.remove, os.rmdir, os.chmod, os.chown, os.utime: dir_fd is last.
    return [(args[0], args[-1])]


def _absolute(path, dir_fd) -> str | None:
    if isinstance(path, int):  # an already open descriptor
        return None
    path = os.fsdecode(path)
    if not os.path.isabs(path) and isinstance(dir_fd, int) and dir_fd >= 0:
        path = os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), path)
    return os.path.abspath(path)


class RealHomeWriteGuard:
    """Record writes made by THIS process under ``root``.

    Built on audit events, so other processes writing to the same directory
    (a running taosmd service) are not reported, and no file is ever read.

    Not seen: subprocesses (they inherit the redirected HOME unless a test
    builds its own environment), SQLite ``ATTACH``, C extensions that open
    files themselves, writes through a descriptor opened earlier, ``os.open``
    of a relative name with ``dir_fd``, and paths that reach ``root`` through
    some other symlink.
    """

    def __init__(self, root: Path | str):
        root = os.path.abspath(os.fspath(root))
        self._roots = (root, os.path.realpath(root))
        self.violations: list[str] = []

    def _covers(self, path: str | None) -> bool:
        return path is not None and any(
            path == root or path.startswith(root + os.sep) for root in self._roots
        )

    def audit(self, event: str, args: tuple) -> None:
        pairs = _written_paths(event, args)
        if not pairs:
            return
        paths = [_absolute(*pair) for pair in pairs]
        hits = [path for path in paths if self._covers(path)]
        if not hits:
            return
        # mkdir(exist_ok=True) or unlink(missing_ok=True) may change nothing.
        if event == "os.mkdir" and os.path.lexists(hits[0]):
            return
        if event in _NEEDS_EXISTING and not (paths[0] and os.path.lexists(paths[0])):
            return
        where = os.environ.get("PYTEST_CURRENT_TEST", "outside any test")
        self.violations.extend(f"{event} {path} [{where}]" for path in hits)


_SESSION_GUARD = RealHomeWriteGuard(_REAL_HOME / ".taosmd")
_ACTIVE_GUARDS = [_SESSION_GUARD]


def _audit_hook(event: str, args: tuple) -> None:
    if event not in _WATCHED_EVENTS:
        return
    for guard in tuple(_ACTIVE_GUARDS):
        try:
            guard.audit(event, args)
        except Exception:  # a hook that raises would break the audited call
            pass


# Audit hooks cannot be removed; installing at import also covers collection
# and module- or session-scoped fixtures.
sys.addaudithook(_audit_hook)


def pytest_sessionfinish(session, exitstatus):
    if _SESSION_GUARD.violations and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    violations = dict.fromkeys(_SESSION_GUARD.violations)
    if violations:
        terminalreporter.section("tests wrote to the real ~/.taosmd", red=True)
        for line in violations:
            terminalreporter.line(line)

_NO_BACKEND_SKIP_MSG = (
    "No live embed backend available. "
    "Install an ONNX model (run scripts/setup.sh or set TAOSMD_ONNX_PATH) "
    "or start the QMD service (qmd serve on http://localhost:7832)."
)


def _resolve_onnx_model_file() -> Path | None:
    """Return the ``model.onnx`` path for a discoverable ONNX backend, else None.

    Honours ``$TAOSMD_ONNX_PATH`` and the default install locations
    (``~/.taosmd/models/minilm-onnx`` and ``$TAOSMD_DIR/models/minilm-onnx``),
    accepting either a root ``model.onnx`` or an ``onnx/model.onnx`` layout.
    Existence is necessary but not sufficient: :func:`_has_onnx_model` loads the
    file before a backend is considered available.
    """
    env = os.environ.get("TAOSMD_ONNX_PATH")
    roots = [Path(env)] if env else []
    roots.extend(_default_model_roots())
    for root in roots:
        candidate = _model_file_in(root)
        if candidate is not None:
            return candidate
    return None


def _default_model_roots() -> list[Path]:
    """The install locations, under the real home even while HOME is redirected."""
    taosmd_dir = os.environ.get("TAOSMD_DIR")
    return [
        _REAL_HOME / ".taosmd" / "models" / "minilm-onnx",
        (Path(taosmd_dir).expanduser() if taosmd_dir else _REAL_HOME / "taosmd")
        / "models"
        / "minilm-onnx",
    ]


def _model_file_in(root: Path) -> Path | None:
    for rel in ("model.onnx", "onnx/model.onnx"):
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


def _has_onnx_model() -> bool:
    """True if an ONNX embedding backend can actually load and embed.

    Loads the model with ONNX Runtime rather than merely checking that a
    ``model.onnx`` file exists, so a truncated or empty file left by an
    interrupted ``scripts/setup.sh`` is treated as "no backend" and the
    guarded tests SKIP instead of failing at embed time.
    """
    model_file = _resolve_onnx_model_file()
    if model_file is None:
        return False
    try:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 4  # silence the load diagnostics on bad files
        options.intra_op_num_threads = 1
        ort.InferenceSession(
            str(model_file),
            options,
            providers=["CPUExecutionProvider"],
        )
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _has_qmd_service() -> bool:
    """True if the QMD embed service is reachable at the default URL.

    Cached for the process lifetime: the cached value is itself a real probe
    response from this session, and a filtered (rather than refused) port would
    otherwise block for the full timeout on every function-scoped fixture call.
    """
    try:
        data = json.dumps({"text": "probe"}).encode()
        req = urllib.request.Request(
            "http://localhost:7832/embed",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _live_backend_available() -> bool:
    """True if a live ONNX or QMD embed backend is actually usable."""
    return _has_onnx_model() or _has_qmd_service()


@pytest.fixture(autouse=True)
def _isolate_home(monkeypatch, tmp_path, request):
    """Point HOME and every default data dir at this test's tmp_path.

    The directory is not created here, so tests that list ``tmp_path`` see only
    what they (or the code under test) put there.
    """
    from taosmd import api, auto_setup, config

    home = tmp_path / "_isolated_home"
    data_dir = str(home / ".taosmd")
    # A live-backend test may rely on the model in the real data dir.
    real_model = _default_model_roots()[0]
    if (
        "live_embed_backend" in request.fixturenames
        and not os.environ.get("TAOSMD_ONNX_PATH")
        and _model_file_in(real_model) is not None
    ):
        monkeypatch.setenv("TAOSMD_ONNX_PATH", str(real_model))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # expanduser on Windows
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("TAOSMD_DATA_DIR", data_dir)
    # These were computed from "~" at import, so HOME alone does not move them.
    monkeypatch.setattr(api, "_DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(config, "_DEFAULT_DATA_DIR", data_dir)
    monkeypatch.setattr(auto_setup, "DEFAULT_DATA_DIR", data_dir)
    # ... and setup() bound the constant as its argument default.
    monkeypatch.setattr(
        auto_setup.setup, "__defaults__",
        (data_dir, *auto_setup.setup.__defaults__[1:]),
    )
    yield


@pytest.fixture(autouse=True)
def _no_real_default_registry(monkeypatch, tmp_path_factory):
    """Keep the agent registry upgrade away from the developer's real ~/.taosmd.

    AgentRegistry upgrades a stranded default-dir registry into any other data
    dir it is built for. Pointing the default location at a path that never
    exists means no test can read the real file or copy it into a tmp dir.
    Tests of the upgrade itself patch ``_default_registry_path`` again (that
    runs after this fixture and wins).
    """
    from taosmd import agents

    nowhere = tmp_path_factory.getbasetemp() / "no-default-registry" / ".taosmd" / "agents.json"
    monkeypatch.setattr(
        agents.AgentRegistry, "_default_registry_path", lambda self: nowhere
    )
    yield


@pytest.fixture(autouse=True)
def _no_reranker_network(monkeypatch):
    """Stop any test from triggering a real reranker model download."""
    from taosmd import recipes

    monkeypatch.setattr(
        recipes, "_fetch_reranker_onnx",
        lambda *a, **k: None, raising=False,
    )
    # Reset the module-level download-status dict so a "downloading" entry from
    # one test cannot leak into the next (it would short-circuit
    # ensure_reranker_model into returning "downloading" without doing work).
    monkeypatch.setattr(recipes, "_RERANKER_DOWNLOADS", {})
    yield


@pytest.fixture
def live_embed_backend():
    """Skip unless a live embed backend (ONNX model or QMD service) is available.

    The ONNX path is verified by loading the model (not just checking that the
    file exists), so a truncated or empty ``model.onnx`` from an interrupted
    ``scripts/setup.sh`` SKIPs here instead of producing confusing embed
    failures later. Configure with ``scripts/setup.sh`` or
    ``TAOSMD_ONNX_PATH``; start the QMD service with ``qmd serve`` on the
    default http://localhost:7832.
    """
    if _live_backend_available():
        return True
    pytest.skip(_NO_BACKEND_SKIP_MSG)
