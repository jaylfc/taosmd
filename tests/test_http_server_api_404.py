"""Unknown GET paths under API roots return the JSON 404, not the SPA index.

Regression: the final GET branch in ``http_server._dispatch`` served the
dashboard SPA for *every* unknown GET when the dashboard is on, API roots
included. So ``GET /a2a/unread`` (a route taOSmd does not have) returned
200 HTML and taOS chat fell into a 502 instead of its local fallback, which
only triggers on a 404.

These tests fail on origin/master and pass once unknown paths under an API
root fall through to the existing JSON 404. The guard tests (SPA for ``/``
and unknown non-API paths, static assets) pass on both master and the fix.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from taosmd import api as taosmd_api
from taosmd import http_server


def _patch_embedder(stores: dict) -> None:
    """Deterministic 8-dim hash embedder so search finds matching text."""
    vmem = stores["vector"]

    async def _fake_embed(text: str, task: str = "search_document") -> list[float]:
        h = int.from_bytes(hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()[:4], "big")
        return [((h >> (i * 4)) & 0xFF) / 255.0 for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]


class _ServerCtx:
    """Handle on a running test server: base URL plus its stores and loop."""

    def __init__(self, url, httpd, stores):
        self.url = url
        self.httpd = httpd
        self.stores = stores

    def run(self, coro):
        """Run a coroutine on the server's thread-affine service loop."""
        return self.httpd.service_loop.run(coro)


@pytest.fixture
def live_server_ctx(tmp_path, monkeypatch):
    """Start the HTTP server on an ephemeral port against an isolated data dir."""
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
        yield _ServerCtx(f"http://{host}:{port}", httpd, stores)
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


@pytest.fixture
def live_server(live_server_ctx):
    """Base URL of a running test server (e.g. ``http://127.0.0.1:54321``)."""
    return live_server_ctx.url


def _post(url: str, payload) -> tuple[int, dict]:
    data = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    return _send(req)


def _get(url: str) -> tuple[int, dict]:
    return _send(urllib.request.Request(url, method="GET"))


def _send(req) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def _get_raw(url: str) -> tuple[int, str, str]:
    """GET returning (status, content_type, body_text) -- for the HTML UI."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read().decode()


# API roots the dispatcher already routes. Unknown GET paths under each must
# fall through to the JSON 404, not the SPA index.html.
API_ROOT_PATHS = (
    "/a2a/does-not-exist",
    "/search/does-not-exist",
    "/tasks/does-not-exist",
    "/health/does-not-exist",
    "/generator-profile/does-not-exist",
)


@pytest.mark.parametrize("path", API_ROOT_PATHS)
def test_unknown_path_under_api_root_returns_json_404(live_server, path):
    status, body = _get(f"{live_server}{path}")
    assert status == 404, f"expected 404 for {path}, got {status}: {body!r}"
    assert body == {"error": f"unknown route: GET {path}"}, body


def test_unknown_path_under_api_root_json_content_type(live_server):
    status, ctype, body = _get_raw(f"{live_server}/a2a/does-not-exist")
    assert status == 404
    assert "application/json" in ctype
    assert json.loads(body) == {"error": "unknown route: GET /a2a/does-not-exist"}


# ----- guards: SPA still served for /, /ui, and unknown non-API paths -----


def test_root_still_serves_spa(live_server):
    status, ctype, html = _get_raw(f"{live_server}/")
    assert status == 200
    assert "text/html" in ctype
    assert "<html" in html.lower()


def test_ui_alias_still_serves_spa(live_server):
    status, ctype, html = _get_raw(f"{live_server}/ui")
    assert status == 200
    assert "text/html" in ctype
    assert "<html" in html.lower()


def test_unknown_non_api_path_still_serves_spa(live_server):
    status, ctype, html = _get_raw(f"{live_server}/some/dashboard/view")
    assert status == 200
    assert "text/html" in ctype
    assert "<html" in html.lower()


def test_static_asset_still_served(live_server):
    # The file name holds a hash that changes with every dashboard build.
    _, _, html = _get_raw(f"{live_server}/")
    script = re.search(r'src="\./(assets/index-[^"]+\.js)"', html)
    assert script, "index.html names no built script"
    status, ctype, body = _get_raw(f"{live_server}/{script.group(1)}")
    assert status == 200
    assert "javascript" in ctype


def test_post_unknown_api_root_still_json_404(live_server):
    status, body = _post(f"{live_server}/a2a/does-not-exist", {})
    assert status == 404
    assert "error" in body


def _extract_dispatcher_roots(text: str) -> set[str]:
    """Extract the first path segment from every route the dispatcher matches.

    Parses source *text* and finds patterns like:
      path == "/xxx",  path.startswith("/xxx"),  path in ("/xxx", "/yyy", ...)
    Returns the string after the leading "/", skipping "/" and "/ui".
    """
    import re

    roots: set[str] = set()

    # path == "/xxx"  (single or double quotes, matching close)
    for m in re.finditer(r"""path\s+==\s+(['"])(/[^'"]+)\1""", text):
        seg = m.group(2).lstrip("/").split("/")[0]
        if seg and seg not in {"", "ui"}:
            roots.add(seg)

    # path.startswith("/xxx")  -- a dot (with optional spaces) before startswith
    for m in re.finditer(r"""path\s*\.\s*startswith\s*\(\s*(['"])(/[^'"]+)\1\s*\)""", text):
        seg = m.group(2).lstrip("/").split("/")[0]
        if seg and seg not in {"", "ui"}:
            roots.add(seg)

    # path in ("/xxx", "/yyy", ...)  -- collect every quoted literal in the group
    for m in re.finditer(r'path\s+in\s*\(([^)]*)\)', text):
        for lit in re.finditer(r"""(['"])(/[^'"]+)\1""", m.group(1)):
            seg = lit.group(2).lstrip("/").split("/")[0]
            if seg and seg not in {"", "ui"}:
                roots.add(seg)

    return roots


def _dispatcher_roots_from_file() -> set[str]:
    """Thin wrapper: read taosmd/http_server.py and extract its dispatcher roots.

    Reads the real module file via ``taosmd.http_server.__file__`` so the guard
    does not depend on the current working directory.
    """
    from pathlib import Path

    from taosmd import http_server

    return _extract_dispatcher_roots(Path(http_server.__file__).read_text(encoding="utf-8"))


def test_extract_dispatcher_roots_sees_every_form():
    """The extractor must see ==, startswith, and every literal in an in (...) tuple."""
    sample = '''def _fake(method, path):
    if method == "GET" and path == "/one":
        return "one"
    if method == "GET" and path.startswith("/two/"):
        return "two"
    if method == "GET" and path in ("/three", "/four"):
        return "three-or-four"
    if method == "GET" and path in ("/", "/ui"):
        return "spa"
'''
    assert _extract_dispatcher_roots(sample) == {"one", "two", "three", "four"}


def test_extract_dispatcher_roots_sees_single_quoted_routes():
    """The extractor must also see route literals written with single quotes."""
    sample = '''def _fake(method, path):
    if method == "GET" and path == '/five':
        return "five"
    if method == "GET" and path.startswith('/six/'):
        return "six"
    if method == "GET" and path in ('/seven', "/eight"):
        return "seven-or-eight"
'''
    assert _extract_dispatcher_roots(sample) == {"five", "six", "seven", "eight"}


def test_drift_guard_api_roots_subset():
    """Assert that every first-path-segment from the dispatcher is in _API_ROOTS.

    This guard catches drift: if a new top-level route is added to the dispatcher
    but forgotten from _API_ROOTS, unknown GET paths under it will incorrectly
    serve the SPA instead of returning JSON 404.
    """
    from taosmd import http_server

    dispatcher_roots = _dispatcher_roots_from_file()
    api_roots = http_server._API_ROOTS
    assert dispatcher_roots <= api_roots, (
        f"Drift: dispatcher roots {dispatcher_roots - api_roots} not in _API_ROOTS {api_roots}"
    )
