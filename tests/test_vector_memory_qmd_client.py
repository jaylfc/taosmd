"""Tests for qmd embed mode owning its own httpx client.

In embed_mode="qmd" no vector was ever stored: VectorMemory.init() was called
with no http_client and _embed_qmd returns [] when self._http is None, so
add() failed for every chunk and search fell back to FTS only. init() now
creates (and owns) its own httpx.AsyncClient when none is passed in qmd mode.
"""

from __future__ import annotations

import asyncio
import json

from taosmd.vector_memory import VectorMemory


def test_qmd_init_creates_owned_client(tmp_path):
    async def go():
        vm = VectorMemory(db_path=str(tmp_path / "v.db"), embed_mode="qmd")
        await vm.init()
        assert vm._http is not None
        await vm.close()
        assert vm._http is None

    asyncio.run(go())


def test_qmd_add_stores_vector_without_explicit_client(tmp_path):
    async def go():
        vm = VectorMemory(db_path=str(tmp_path / "v.db"), embed_mode="qmd")
        await vm.init()

        class _Resp:
            status_code = 200

            def json(self):
                return {"embedding": [0.1] * 384}

        async def fake_post(*args, **kwargs):
            return _Resp()

        vm._http.post = fake_post  # type: ignore[assignment]
        rid = await vm.add("hello world")
        await vm.close()
        return rid

    rid = asyncio.run(go())
    assert rid >= 0


def test_caller_client_not_closed(tmp_path):
    async def go():
        closed = {"flag": False}

        class FakeClient:
            async def aclose(self):
                closed["flag"] = True

        client = FakeClient()
        vm = VectorMemory(db_path=str(tmp_path / "v.db"), embed_mode="qmd")
        await vm.init(http_client=client)
        await vm.close()
        assert closed["flag"] is False

    asyncio.run(go())


def test_non_qmd_mode_has_no_client(tmp_path):
    async def go():
        vm = VectorMemory(db_path=str(tmp_path / "v.db"), embed_mode="onnx")
        await vm.init()
        assert vm._http is None
        await vm.close()

    asyncio.run(go())


def test_qmd_embed_posts_to_configured_route_url(tmp_path, monkeypatch):
    """A configured embed_route.url is the URL _embed_qmd POSTs to."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    cfg.set_embed_route(url="http://custom-gateway:9999", data_dir=str(data_dir))

    async def go():
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            data_dir=str(data_dir),
        )
        await vm.init()

        captured = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {"embedding": [0.1] * 384}

        async def fake_post(url, **kwargs):
            captured["url"] = str(url)
            return _Resp()

        vm._http.post = fake_post  # type: ignore[assignment]
        await vm.embed("hello world")
        await vm.close()
        return captured

    captured = asyncio.run(go())
    assert captured["url"] == "http://custom-gateway:9999/embed"


def test_qmd_embed_default_url_matches_master(tmp_path, monkeypatch):
    """With embed_route.url unset, the POST URL is byte for byte master's
    http://localhost:7832/embed."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    assert cfg.get_embed_route(data_dir=str(data_dir)) == "http://localhost:7832"

    async def go():
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            data_dir=str(data_dir),
        )
        await vm.init()
        assert vm._qmd_url == "http://localhost:7832"

        captured = {}

        class _Resp:
            status_code = 200

            def json(self):
                return {"embedding": [0.1] * 384}

        async def fake_post(url, **kwargs):
            captured["url"] = str(url)
            return _Resp()

        vm._http.post = fake_post  # type: ignore[assignment]
        await vm.embed("hello world")
        await vm.close()
        return captured

    captured = asyncio.run(go())
    assert captured["url"] == "http://localhost:7832/embed"


def test_embed_route_env_beats_config_beats_default(tmp_path, monkeypatch):
    """TAOSMD_EMBED_ROUTE_URL wins over config; config wins over default."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    cfg.set_embed_route(url="http://config-gateway:5555", data_dir=str(data_dir))

    async def go(capture=None):
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            data_dir=str(data_dir),
        )
        await vm.init()

        if capture is not None:

            class _Resp:
                status_code = 200

                def json(self):
                    return {"embedding": [0.1] * 384}

            async def fake_post(url, **kwargs):
                capture["url"] = str(url)
                return _Resp()

            vm._http.post = fake_post  # type: ignore[assignment]
            await vm.embed("hello world")
        await vm.close()
        return vm._qmd_url

    # config wins over default when the env var is unset
    captured: dict = {}
    assert asyncio.run(go(capture=captured)) == "http://config-gateway:5555"
    assert captured["url"] == "http://config-gateway:5555/embed"

    # env wins over config
    monkeypatch.setenv("TAOSMD_EMBED_ROUTE_URL", "http://env-gateway:6666")
    assert asyncio.run(go()) == "http://env-gateway:6666"


def test_embed_route_explicit_qmd_url_beats_config(tmp_path, monkeypatch):
    """An explicitly passed qmd_url wins over the configured route."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    cfg.set_embed_route(url="http://config-gateway:5555", data_dir=str(data_dir))

    async def go():
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            qmd_url="http://explicit:7777",
            data_dir=str(data_dir),
        )
        await vm.init()
        await vm.close()
        return vm._qmd_url

    assert asyncio.run(go()) == "http://explicit:7777"


def test_embed_route_whitespace_url_falls_back_to_default(tmp_path, monkeypatch):
    """A whitespace-only embed_route.url is treated as unset → default URL."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    (data_dir / "config.json").write_text(
        json.dumps({"embed_route": {"url": "   "}})
    )

    async def go():
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            data_dir=str(data_dir),
        )
        await vm.init()
        await vm.close()
        return vm._qmd_url

    assert asyncio.run(go()) == "http://localhost:7832"


def test_set_embed_route_clear_without_url(tmp_path, monkeypatch):
    """set_embed_route(clear=True) works with no url argument."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    cfg.set_embed_route(url="http://config-gateway:5555", data_dir=str(data_dir))
    cfg.set_embed_route(clear=True, data_dir=str(data_dir))

    assert cfg.get_embed_route(data_dir=str(data_dir)) == "http://localhost:7832"


def test_embed_route_env_wins_after_clear(tmp_path, monkeypatch):
    """TAOSMD_EMBED_ROUTE_URL still wins after set_embed_route(clear=True)."""
    monkeypatch.delenv("TAOSMD_EMBED_ROUTE_URL", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    monkeypatch.setenv("TAOSMD_EMBED_ROUTE_URL", "http://env-gateway:6666")
    cfg.set_embed_route(url="http://config-gateway:5555", data_dir=str(data_dir))
    cfg.set_embed_route(clear=True, data_dir=str(data_dir))

    async def go():
        vm = VectorMemory(
            db_path=str(tmp_path / "v.db"),
            embed_mode="qmd",
            data_dir=str(data_dir),
        )
        await vm.init()
        await vm.close()
        return vm._qmd_url

    assert asyncio.run(go()) == "http://env-gateway:6666"
