"""Tests for the /version endpoint and the capability contract (taosmd.capabilities).

Why this exists: a taOSmd server answers unknown non-API paths with the
dashboard SPA (200 text/html), so "the route returned 200" proves nothing about
what a build supports. /version publishes stable contract identifiers so a
consumer can ask "does this box actually speak collections" and get a real
answer, and the tests below exist to make sure the answer cannot be a lie.
"""

from __future__ import annotations
import hashlib

import importlib.metadata
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from taosmd import __version__, capabilities
from taosmd import api as taosmd_api
from taosmd import http_server


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so no ONNX/QMD model is needed."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


def _get(url: str) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """Base URL of a running token-less test server."""
    data_dir = tmp_path / "taosmd-data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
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


# ---------------------------------------------------------------------------
# module-level capability derivation
# ---------------------------------------------------------------------------


def test_capabilities_are_contract_identifiers_with_version_suffix():
    """Every advertised capability is `<name>.v<N>`, never a bare feature name.

    The suffix is the contract: a breaking change to collections must surface
    as `collections.v2`, a visible break consumers can pin against, rather than
    `collections` quietly meaning something new.
    """
    caps = capabilities.capabilities()
    assert caps, "expected a non-empty capability list"
    assert caps == sorted(caps), "capability list must be stably sorted"
    assert len(caps) == len(set(caps)), "capability list must not repeat entries"
    for cap in caps:
        name, _, ver = cap.rpartition(".")
        assert name, f"{cap!r} has no contract name"
        assert ver.startswith("v") and ver[1:].isdigit(), f"{cap!r} lacks a .vN suffix"


def test_capabilities_include_collections_and_grants_on_this_build():
    """This build ships collections, so it must say so."""
    caps = capabilities.capabilities()
    assert "collections.v1" in caps
    assert "grants.v1" in caps
    assert "a2a.v1" in caps
    assert "tasks.v1" in caps
    assert "temporal.v1" in caps


def test_capability_is_dropped_when_its_backing_symbol_is_missing(monkeypatch):
    """A capability cannot be advertised by a build that lacks the code.

    This is the anti-drift property: the list is derived by probing the real
    implementation, so deleting the code deletes the claim rather than leaving
    a stale boast.
    """
    from taosmd import service

    probe = capabilities.probe_for("collections.v1")
    victim = probe.symbols[0]
    assert hasattr(service, victim)
    monkeypatch.delattr(service, victim)
    capabilities.reset_caches()

    caps = capabilities.capabilities()
    assert "collections.v1" not in caps
    # Unrelated capabilities are unaffected.
    assert "a2a.v1" in caps

    capabilities.reset_caches()


def test_capability_declarations_do_not_diverge_from_the_http_surface():
    """Each declared capability's routes must actually exist in the dispatcher.

    The declaration table sits next to nothing but this test; if someone adds a
    capability without wiring its routes (or renames a route out from under a
    capability) this fails.
    """
    source = Path(http_server.__file__).read_text(encoding="utf-8")
    dispatch = source[source.index("def _make_handler") :]
    for probe in capabilities.all_probes():
        assert probe.route_markers, f"{probe.name} declares no route markers"
        for marker in probe.route_markers:
            assert marker in dispatch, (
                f"capability {probe.name} claims marker {marker!r} but it is "
                "absent from the HTTP dispatcher"
            )


def test_every_declared_capability_probe_resolves_on_this_build():
    """No declared capability is unresolvable here (catches typo'd symbols)."""
    declared = {p.name for p in capabilities.all_probes()}
    assert set(capabilities.capabilities()) == declared


# ---------------------------------------------------------------------------
# commit / built_at resolution
# ---------------------------------------------------------------------------


def test_commit_is_null_when_the_package_is_not_a_git_checkout(tmp_path):
    """A pip install with no build stamp reports commit: null, never an error."""
    pkg = tmp_path / "site-packages" / "taosmd"
    pkg.mkdir(parents=True)
    commit, source = capabilities.resolve_commit(pkg)
    assert commit is None
    assert source is None


def test_commit_resolves_from_a_git_checkout(tmp_path):
    """A checkout with .git/HEAD pointing at a branch resolves that branch's sha."""
    root = tmp_path / "repo"
    pkg = root / "taosmd"
    pkg.mkdir(parents=True)
    git = root / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/master\n")
    sha = "0123456789abcdef0123456789abcdef01234567"
    (git / "refs" / "heads" / "master").write_text(sha + "\n")

    commit, source = capabilities.resolve_commit(pkg)
    assert commit == sha
    assert source == "git"


def test_commit_resolves_from_packed_refs(tmp_path):
    """Branch refs that have been packed still resolve (no loose ref file)."""
    root = tmp_path / "repo"
    pkg = root / "taosmd"
    pkg.mkdir(parents=True)
    git = root / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/master\n")
    sha = "89abcdef0123456789abcdef0123456789abcdef"
    (git / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        f"{sha} refs/heads/master\n"
    )

    commit, source = capabilities.resolve_commit(pkg)
    assert commit == sha


def test_commit_resolves_detached_head(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "taosmd"
    pkg.mkdir(parents=True)
    git = root / ".git"
    git.mkdir()
    sha = "abcdef0123456789abcdef0123456789abcdef01"
    (git / "HEAD").write_text(sha + "\n")

    commit, source = capabilities.resolve_commit(pkg)
    assert commit == sha


def test_commit_resolution_never_raises_on_a_corrupt_git_dir(tmp_path):
    """Garbage in .git degrades to null rather than breaking the endpoint."""
    root = tmp_path / "repo"
    pkg = root / "taosmd"
    pkg.mkdir(parents=True)
    git = root / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/gone\n")

    commit, source = capabilities.resolve_commit(pkg)
    assert commit is None
    assert source is None


def test_commit_prefers_a_build_stamp_over_the_checkout(tmp_path, monkeypatch):
    """A wheel built with a stamp reports the stamped sha."""
    monkeypatch.setattr(
        capabilities, "_build_stamp", lambda: {"commit": "f" * 40, "built_at": None}
    )
    commit, source = capabilities.resolve_commit(Path(tmp_path))
    assert commit == "f" * 40
    assert source == "build-stamp"


def test_build_info_is_cached_and_shaped(monkeypatch):
    """build_info() is resolved once at import and returns the documented keys."""
    info = capabilities.build_info()
    assert set(info) == {"commit", "commit_source", "built_at", "built_at_source"}
    assert info["commit"] is None or (
        isinstance(info["commit"], str) and len(info["commit"]) == 40
    )
    assert info["commit_source"] in (None, "git", "build-stamp")
    assert info["built_at"] is None or info["built_at"].endswith("Z")
    # Cached but copy-on-read: a caller cannot poison the cached answer.
    info["commit"] = "tampered"
    assert capabilities.build_info()["commit"] != "tampered"


def test_capabilities_are_copy_on_read():
    """Mutating the returned list cannot poison the cached capability answer."""
    caps = capabilities.capabilities()
    caps.append("fake.v9")
    assert "fake.v9" not in capabilities.capabilities()


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------


def test_version_endpoint_shape(live_server):
    status, body = _get(f"{live_server}/version")
    assert status == 200, body
    assert set(body) == {
        "version",
        "commit",
        "commit_source",
        "built_at",
        "built_at_source",
        "capabilities",
    }
    assert body["version"] == __version__
    assert isinstance(body["capabilities"], list)
    assert all(isinstance(c, str) for c in body["capabilities"])
    assert "collections.v1" in body["capabilities"]
    assert body["commit"] is None or isinstance(body["commit"], str)
    assert body["built_at"] is None or isinstance(body["built_at"], str)


def test_version_matches_the_module_derivation(live_server):
    """The endpoint must not maintain its own idea of the capability list."""
    _, body = _get(f"{live_server}/version")
    assert body["capabilities"] == capabilities.capabilities()


def test_health_keeps_its_existing_contract(live_server):
    """taOS and the dashboard already consume status+version; ADD only.

    This assertion is deliberately explicit so a future change cannot silently
    break the existing consumers.
    """
    status, body = _get(f"{live_server}/health")
    assert status == 200
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]
    assert body["version"] == __version__


def test_health_gains_the_capability_list(live_server):
    _, body = _get(f"{live_server}/health")
    assert body["capabilities"] == capabilities.capabilities()


def test_version_and_health_leak_nothing_sensitive(live_server):
    """No paths, tokens, or config values beyond version + capabilities."""
    allowed_version = {
        "version",
        "commit",
        "commit_source",
        "built_at",
        "built_at_source",
        "capabilities",
    }
    _, version_body = _get(f"{live_server}/version")
    _, health_body = _get(f"{live_server}/health")
    assert set(version_body) <= allowed_version
    assert set(health_body) <= {"status", "version", "commit", "commit_source", "capabilities", "sealing", "sealing_redacted", "vectors"}

    for body in (version_body, health_body):
        blob = json.dumps(body)
        assert "/" not in blob.replace("\\/", ""), f"looks like a path leaked: {blob}"
        for banned in ("token", "data_dir", "home", "secret", "password"):
            assert banned not in blob.lower(), f"{banned!r} leaked in {blob}"


# ---------------------------------------------------------------------------
# NEW TESTS for tsk-jgen4d
# ---------------------------------------------------------------------------


def test_health_reports_commit_matching_version_route(live_server):
    """GET /health and GET /version must report identical commit and commit_source."""
    _, health_body = _get(f"{live_server}/health")
    _, version_body = _get(f"{live_server}/version")

    # Both must have commit and commit_source
    assert "commit" in health_body, "health missing commit"
    assert "commit_source" in health_body, "health missing commit_source"
    assert health_body["commit"] == version_body["commit"]
    assert health_body["commit_source"] == version_body["commit_source"]

    # Existing fields must still be present with old types
    assert "status" in health_body
    assert health_body["status"] == "ok"
    assert isinstance(health_body["version"], str) and health_body["version"]
    assert isinstance(health_body["capabilities"], list)


def test_version_matches_pyproject(live_server):
    """taosmd.__version__ equals the version line parsed from the repo's pyproject.toml,
    and GET /health 'version' equals it too."""
    # Parse version from pyproject.toml at repo root
    repo_root = Path(__file__).parent.parent
    pyproject = repo_root / "pyproject.toml"
    content = pyproject.read_text(encoding="utf-8")
    pyproject_version = None
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("version = "):
            # version = "0.4.1"
            pyproject_version = line.split("=", 1)[1].strip().strip('"')
            break
    assert pyproject_version is not None, "could not parse version from pyproject.toml"

    # In a git checkout with the release anchor the version comes from the
    # tag (pyproject.toml still carries the stale committed value there).
    import taosmd

    expected = taosmd._git_version(repo_root) or pyproject_version

    # Module version must match
    assert __version__ == expected, f"{__version__} != {expected}"

    # GET /health version must also match
    _, health_body = _get(f"{live_server}/health")
    assert health_body["version"] == expected


def test_version_never_raises_without_metadata(monkeypatch, tmp_path):
    """Monkeypatch importlib.metadata.version to raise PackageNotFoundError,
    reload the resolution (factor it into a small private function _resolve_version()
    that __init__ calls, and test that function), and assert it returns the pyproject
    version; with the pyproject path also pointed at a missing file it returns '0+unknown'."""
    import taosmd

    # Test that _resolve_version returns pyproject version when metadata raises
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda _: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
    )
    # Point pyproject to the real one
    # (a copy outside any git checkout, so the tag-derived version is not used)
    repo_root = Path(__file__).parent.parent
    pyproject_path = tmp_path / "pyproject.toml"
    pyproject_path.write_bytes((repo_root / "pyproject.toml").read_bytes())
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", pyproject_path)

    # Reload the resolution
    version = taosmd._resolve_version()
    # Should get the pyproject version (0.4.1)
    assert version == "0.4.1"

    # Now point at a missing pyproject
    missing_path = tmp_path / "missing" / "pyproject.toml"
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", missing_path)
    version = taosmd._resolve_version()
    assert version == "0+unknown"


def test_checkout_pyproject_wins_over_stale_metadata(monkeypatch, tmp_path):
    """Metadata says '0.0.1', pyproject says '9.9.9' in a tmp dir -> '9.9.9'."""
    import taosmd

    # Create a fake pyproject with version 9.9.9
    fake_pkg = tmp_path / "taosmd"
    fake_pkg.mkdir()
    fake_pyproject = fake_pkg.parent / "pyproject.toml"
    fake_pyproject.write_text('[project]\nname = "taosmd"\nversion = "9.9.9"\n')

    # Monkeypatch metadata to return 0.0.1
    monkeypatch.setattr("importlib.metadata.version", lambda _: "0.0.1")
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", fake_pyproject)

    version = taosmd._resolve_version()
    assert version == "9.9.9", f"expected 9.9.9, got {version}"


# ---------------------------------------------------------------------------
# public by design, even with a server token configured
# ---------------------------------------------------------------------------


@pytest.fixture
def token_server(tmp_path, monkeypatch):
    """Server with a server_token configured; yields (base_url, token)."""
    data_dir = tmp_path / "token-data"
    data_dir.mkdir()
    token = "test-bearer-token-version"
    (data_dir / "config.json").write_text(json.dumps({"server_token": token}))

    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir))
    stores = httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    _patch_embedder(stores)

    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", token
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        httpd.service_loop.close()


def _raw_get(url: str) -> tuple[int, dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_version_is_public_when_a_server_token_is_configured(token_server):
    base_url, _ = token_server
    status, body = _raw_get(f"{base_url}/version")
    assert status == 200, body
    assert body["version"] == __version__
    assert "collections.v1" in body["capabilities"]


def test_health_stays_public_when_a_server_token_is_configured(token_server):
    base_url, _ = token_server
    status, body = _raw_get(f"{base_url}/health")
    assert status == 200
    assert body["status"] == "ok"
    assert "capabilities" in body


def test_data_plane_is_still_gated_alongside_the_public_version(token_server):
    """Sanity: making /version public did not open the data plane."""
    base_url, _ = token_server
    status, _ = _raw_get(f"{base_url}/projects")
    assert status == 401


# ---------------------------------------------------------------------------
# NEW TESTS for tsk-zsd75a (version source)
# ---------------------------------------------------------------------------


def test_resolve_version_without_tomllib(monkeypatch, tmp_path):
    """tomllib unavailable (as on Python 3.10) must not break pyproject resolution."""
    import sys

    monkeypatch.setitem(sys.modules, "tomllib", None)

    fake_pkg = tmp_path / "taosmd"
    fake_pkg.mkdir()
    fake_pyproject = fake_pkg.parent / "pyproject.toml"
    fake_pyproject.write_text('[project]\nname = "taosmd"\nversion = "7.7.7"\n')

    import taosmd

    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", fake_pyproject)
    assert taosmd._resolve_version() == "7.7.7"


def test_import_taosmd_without_tomllib():
    """`import taosmd` must succeed with tomllib blocked (the Python 3.10 case)."""
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).parent.parent
    code = "import sys; sys.modules['tomllib'] = None; import taosmd; print(taosmd.__version__)"
    env = dict(os.environ, PYTHONPATH=str(repo_root))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip(), proc.stderr


def test_foreign_pyproject_is_ignored(monkeypatch, tmp_path):
    """A foreign project's pyproject must not override installed metadata."""
    import taosmd

    fake_pkg = tmp_path / "taosmd"
    fake_pkg.mkdir()
    fake_pyproject = fake_pkg.parent / "pyproject.toml"
    fake_pyproject.write_text('[project]\nname = "someone-else"\nversion = "9.9.9"\n')

    monkeypatch.setattr("importlib.metadata.version", lambda _: "1.2.3")
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", fake_pyproject)

    assert taosmd._resolve_version() == "1.2.3"


def test_line_reader_matches_tomllib_on_repo_pyproject(monkeypatch, tmp_path):
    """tomllib and the stdlib line reader must agree on the real pyproject."""
    import sys

    import taosmd

    repo_root = Path(__file__).parent.parent
    # a copy outside any git checkout, so the tag-derived version is not used
    copy = tmp_path / "pyproject.toml"
    copy.write_bytes((repo_root / "pyproject.toml").read_bytes())
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", copy)

    with_tomllib = taosmd._resolve_version()
    assert with_tomllib == "0.4.1"

    monkeypatch.setitem(sys.modules, "tomllib", None)
    without_tomllib = taosmd._resolve_version()
    assert without_tomllib == with_tomllib == "0.4.1"


def test_metadata_error_never_raises(monkeypatch, tmp_path):
    """Any metadata error degrades to 0+unknown, never propagates at import."""
    import taosmd

    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda _: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    missing = tmp_path / "missing" / "pyproject.toml"
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", missing)

    assert taosmd._resolve_version() == "0+unknown"


def test_resolve_version_handles_bad_pyproject(monkeypatch, tmp_path):
    """A non-UTF-8 or unreadable pyproject.toml must not raise at import;
    the resolver falls through to metadata or '0+unknown'."""
    import taosmd

    # Create a pyproject with invalid UTF-8 bytes
    bad_pyproject = tmp_path / "pyproject.toml"
    bad_pyproject.write_bytes(b"\xff\xfe")  # Invalid UTF-8

    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", bad_pyproject)
    monkeypatch.setattr(
        "importlib.metadata.version",
        lambda _: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
    )

    # Must not raise UnicodeDecodeError; falls through to '0+unknown'
    version = taosmd._resolve_version()
    assert version == "0+unknown"


def test_resolve_version_name_normalisation(monkeypatch, tmp_path):
    """Name variants that normalise to 'taosmd' are accepted; others ignored."""
    import taosmd

    for name in ("Taos_MD", "taos-md", "TAOSMD", "taosmd"):
        fake_pyproject = tmp_path / f"pyproject_{name}.toml"
        fake_pyproject.write_text(f'[project]\nname = "{name}"\nversion = "1.2.3"\n')
        monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", fake_pyproject)
        monkeypatch.setattr(
            "importlib.metadata.version",
            lambda _: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
        )
        assert taosmd._resolve_version() == "1.2.3", f"failed for name {name!r}"

    # Non-matching name falls through
    fake_pyproject = tmp_path / "pyproject_other.toml"
    fake_pyproject.write_text('[project]\nname = "other"\nversion = "9.9.9"\n')
    monkeypatch.setattr(taosmd, "_PYPROJECT_PATH", fake_pyproject)
    monkeypatch.setattr("importlib.metadata.version", lambda _: "5.5.5")
    assert taosmd._resolve_version() == "5.5.5"
