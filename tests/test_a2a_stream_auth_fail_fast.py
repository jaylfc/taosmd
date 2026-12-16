"""a2a-watch / a2a-bridge must fail fast when the bus refuses them.

An enforce-mode bus answers a tokenless ``GET /a2a/stream`` with 401 (403 for
a refused token). The streaming client used to treat every error as a
transient transport failure and retry forever; an auth refusal is permanent,
so it must stop, say so on stderr and exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import threading

import pytest

pytest.importorskip("jwt")
pytest.importorskip("cryptography")

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from taosmd import api as taosmd_api
from taosmd import config as cfg
from taosmd import http_server, registry_auth
from taosmd.cli import _a2a_bridge_cmd, _a2a_stream, _a2a_watch_cmd
from taosmd.registry_auth import REGISTRY_ISS

BUS = "bus-stream-fail-fast"
_PUB_PEM = (
    Ed25519PrivateKey.generate().public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
)


def _opener(url, token=None):
    if url.endswith("pubkey"):
        return json.dumps({"pubkey": _PUB_PEM})
    return json.dumps([])


@pytest.fixture
def enforce_base(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})
    cfg.set_a2a_auth_enforce(True, str(data_dir))
    ver = registry_auth.verifier_from_url(
        "http://reg.test", opener=_opener, expected_iss=REGISTRY_ISS, bus_id=BUS,
    )
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=str(data_dir), verifier=ver)
    httpd.service_loop.run(taosmd_api._ensure_stores(str(data_dir)))
    host, port = httpd.server_address[:2]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://{host}:{port}"
    httpd.shutdown()
    httpd.server_close()
    t.join(timeout=5)
    httpd.service_loop.close()


def _run_bounded(fn, timeout=15):
    """Run ``fn`` in a daemon thread; return (finished, result)."""
    box = {}

    def _target():
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    th = threading.Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout)
    return (not th.is_alive()), box


def test_watch_exits_nonzero_on_401(enforce_base, capsys):
    args = argparse.Namespace(cmd="a2a-watch", channel=None, server=enforce_base,
                              exclude=None, count=1)
    done, box = _run_bounded(lambda: _a2a_watch_cmd(args))
    assert done, "a2a-watch kept retrying a 401"
    assert box.get("result") == 1
    assert "401" in capsys.readouterr().err


def test_bridge_exits_nonzero_on_401(enforce_base, capsys):
    args = argparse.Namespace(cmd="a2a-bridge", channel=None, server=enforce_base,
                              trigger="true", exclude=None, debounce=0.0,
                              max_concurrency=1, count=1)
    done, box = _run_bounded(lambda: _a2a_bridge_cmd(args))
    assert done, "a2a-bridge kept retrying a 401"
    assert box.get("result") == 1
    assert "401" in capsys.readouterr().err


def test_stream_generator_raises_on_auth_refusal(enforce_base):
    def _consume():
        return list(_a2a_stream(enforce_base, None, None, since=None))

    done, box = _run_bounded(_consume)
    assert done, "stream generator kept retrying a 401"
    assert "error" in box
