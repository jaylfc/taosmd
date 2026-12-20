"""Tests for model role resolution (tsk-x6kvdp).

Validates that:
- Default model strings are unchanged without config
- Config roles override defaults
- Explicit arguments beat config
- Unknown roles are rejected
- Memory model resolution is untouched
"""

import asyncio
import json
import logging
import os
from pathlib import Path

import pytest


def _run(coro):
    return asyncio.run(coro)


def test_defaults_unchanged_without_config(tmp_path, monkeypatch):
    """No config.json → crystallize/reflect/expand_query_llm use 'qwen3:4b',
    reranker uses '<data_dir>/models/cross-encoder-onnx' and CPU provider."""
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore
    from taosmd.query_expansion import expand_query_llm
    from taosmd.cross_encoder import CrossEncoderReranker

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # No config.json exists
    assert not (data_dir / "config.json").exists()

    # Test crystallize
    cs = CrystalStore(db_path=data_dir / "crystals.db")
    _run(cs.init())
    try:
        # Stub llm_complete to capture model
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "NARRATIVE: test\nOUTCOMES:\n- ok\nLESSONS:\n- none\nFILES:\n- none"

        lc.llm_complete = capture_model
        try:
            _run(cs.crystallize(
                session_id="test-session",
                turns=[{"role": "user", "content": "hello", "timestamp": 1.0}],
                agent_name=None,
                llm_url="http://localhost:11434",
                data_dir=str(data_dir),
            ))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "qwen3:4b", f"crystallize model: {captured_model.get('model')}"
    finally:
        _run(cs.close())

    # Test reflect
    # Create a minimal KG stub
    class KGStub:
        async def query_entity(self, entity, track_access=False):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]
        async def timeline(self, limit=100):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]

    kg = KGStub()
    is_store = InsightStore(db_path=data_dir / "insights.db")
    _run(is_store.init())
    try:
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "insight text"

        lc.llm_complete = capture_model
        try:
            _run(is_store.reflect(kg=kg, llm_url="http://localhost:11434", data_dir=str(data_dir)))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "qwen3:4b", f"reflect model: {captured_model.get('model')}"
    finally:
        _run(is_store.close())

    # Test expand_query_llm
    captured_model = {}

    async def capture_model(client, url, model, *args, **kwargs):
        captured_model["model"] = model
        return "REFORMULATIONS:\n1. test\nENTITIES:\n- test"

    import taosmd.llm_complete as lc
    original = lc.llm_complete
    lc.llm_complete = capture_model
    try:
        _run(expand_query_llm("test query", llm_url="http://localhost:11434", data_dir=str(data_dir)))
    finally:
        lc.llm_complete = original

    assert captured_model.get("model") == "qwen3:4b", f"expand_query_llm model: {captured_model.get('model')}"

    # Test CrossEncoderReranker defaults
    monkeypatch.setenv("TAOSMD_DIR", str(tmp_path / "no-install"))
    # No config and no model under data_dir: target is <data_dir>/models/cross-encoder-onnx
    # (the default changed on purpose: the loader and setup now share one path
    # under the served data dir, not the process working directory).
    reranker = CrossEncoderReranker(data_dir=str(data_dir))
    assert reranker._onnx_path == str(data_dir / "models" / "cross-encoder-onnx"), f"reranker path: {reranker._onnx_path}"
    assert reranker._provider == "CPUExecutionProvider", f"reranker provider: {reranker._provider}"


def test_config_role_overrides_default(tmp_path):
    """set_model_role() → functions use configured model."""
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore
    from taosmd.query_expansion import expand_query_llm
    from taosmd.cross_encoder import CrossEncoderReranker
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Set config roles
    cfg.set_model_role("crystallize", "ollama:gemma4:31b", data_dir=str(data_dir))
    cfg.set_model_role("reflect", "ollama:granite4:8b", data_dir=str(data_dir))
    cfg.set_model_role("query_expansion", "ollama:llama3.1:8b", data_dir=str(data_dir))
    cfg.set_model_role("cross_encoder_path", "/custom/path", data_dir=str(data_dir))
    cfg.set_model_role("cross_encoder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    # Test crystallize
    cs = CrystalStore(db_path=data_dir / "crystals.db")
    _run(cs.init())
    try:
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "NARRATIVE: test\nOUTCOMES:\n- ok\nLESSONS:\n- none\nFILES:\n- none"

        lc.llm_complete = capture_model
        try:
            _run(cs.crystallize(
                session_id="test-session",
                turns=[{"role": "user", "content": "hello", "timestamp": 1.0}],
                agent_name=None,
                llm_url="http://localhost:11434",
                data_dir=str(data_dir),
            ))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "ollama:gemma4:31b", f"crystallize model: {captured_model.get('model')}"
    finally:
        _run(cs.close())

    # Test reflect
    class KGStub:
        async def query_entity(self, entity, track_access=False):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]
        async def timeline(self, limit=100):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]

    kg = KGStub()
    is_store = InsightStore(db_path=data_dir / "insights.db")
    _run(is_store.init())
    try:
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "insight text"

        lc.llm_complete = capture_model
        try:
            _run(is_store.reflect(kg=kg, llm_url="http://localhost:11434", data_dir=str(data_dir)))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "ollama:granite4:8b", f"reflect model: {captured_model.get('model')}"
    finally:
        _run(is_store.close())

    # Test expand_query_llm
    captured_model = {}
    async def capture_model(client, url, model, *args, **kwargs):
        captured_model["model"] = model
        return "REFORMULATIONS:\n1. test\nENTITIES:\n- test"

    import taosmd.llm_complete as lc
    original = lc.llm_complete
    lc.llm_complete = capture_model
    try:
        _run(expand_query_llm("test query", llm_url="http://localhost:11434", data_dir=str(data_dir)))
    finally:
        lc.llm_complete = original

    assert captured_model.get("model") == "ollama:llama3.1:8b", f"expand_query_llm model: {captured_model.get('model')}"

    # Test CrossEncoderReranker config
    reranker = CrossEncoderReranker(data_dir=str(data_dir))
    assert reranker._onnx_path == "/custom/path", f"reranker path: {reranker._onnx_path}"
    assert reranker._provider == "CUDAExecutionProvider", f"reranker provider: {reranker._provider}"


def test_explicit_argument_beats_config(tmp_path):
    """Config sets a role, explicit argument wins."""
    from taosmd.crystallize import CrystalStore
    from taosmd.reflect import InsightStore
    from taosmd.query_expansion import expand_query_llm
    from taosmd.cross_encoder import CrossEncoderReranker
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("crystallize", "ollama:gemma4:31b", data_dir=str(data_dir))
    cfg.set_model_role("reflect", "ollama:granite4:8b", data_dir=str(data_dir))
    cfg.set_model_role("query_expansion", "ollama:llama3.1:8b", data_dir=str(data_dir))

    # Test crystallize with explicit model
    cs = CrystalStore(db_path=data_dir / "crystals.db")
    _run(cs.init())
    try:
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "NARRATIVE: test\nOUTCOMES:\n- ok\nLESSONS:\n- none\nFILES:\n- none"

        lc.llm_complete = capture_model
        try:
            _run(cs.crystallize(
                session_id="test-session",
                turns=[{"role": "user", "content": "hello", "timestamp": 1.0}],
                agent_name=None,
                llm_url="http://localhost:11434",
                model="explicit-model",
                data_dir=str(data_dir),
            ))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "explicit-model", f"crystallize model: {captured_model.get('model')}"
    finally:
        _run(cs.close())

    # Test reflect with explicit model
    class KGStub:
        async def query_entity(self, entity, track_access=False):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]
        async def timeline(self, limit=100):
            return [{"subject": "a", "predicate": "p", "object": "b"},
                    {"subject": "c", "predicate": "p", "object": "d"}]

    kg = KGStub()
    is_store = InsightStore(db_path=data_dir / "insights.db")
    _run(is_store.init())
    try:
        import taosmd.llm_complete as lc
        original = lc.llm_complete
        captured_model = {}

        async def capture_model(client, url, model, *args, **kwargs):
            captured_model["model"] = model
            return "insight text"

        lc.llm_complete = capture_model
        try:
            _run(is_store.reflect(kg=kg, llm_url="http://localhost:11434", model="explicit-reflect", data_dir=str(data_dir)))
        finally:
            lc.llm_complete = original

        assert captured_model.get("model") == "explicit-reflect", f"reflect model: {captured_model.get('model')}"
    finally:
        _run(is_store.close())

    # Test expand_query_llm with explicit model
    captured_model = {}
    async def capture_model(client, url, model, *args, **kwargs):
        captured_model["model"] = model
        return "REFORMULATIONS:\n1. test\nENTITIES:\n- test"

    import taosmd.llm_complete as lc
    original = lc.llm_complete
    lc.llm_complete = capture_model
    try:
        _run(expand_query_llm("test query", llm_url="http://localhost:11434", model="explicit-expand", data_dir=str(data_dir)))
    finally:
        lc.llm_complete = original

    assert captured_model.get("model") == "explicit-expand", f"expand_query_llm model: {captured_model.get('model')}"

    # Test CrossEncoderReranker with explicit args
    reranker = CrossEncoderReranker(onnx_path="/explicit/path", provider="CUDAExecutionProvider", data_dir=str(data_dir))
    assert reranker._onnx_path == "/explicit/path"
    assert reranker._provider == "CUDAExecutionProvider"


def test_unknown_role_rejected(tmp_path):
    """set_model_role('nope', 'x') raises ValueError naming valid roles."""
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    with pytest.raises(ValueError) as exc:
        cfg.set_model_role("nope", "x", data_dir=str(data_dir))
    assert "nope" in str(exc.value)
    # Should list valid roles
    valid_roles = {"crystallize", "reflect", "query_expansion", "cross_encoder_path", "cross_encoder_provider"}
    for role in valid_roles:
        assert role in str(exc.value), f"Valid role {role} not in error message"


def test_memory_model_resolution_untouched(tmp_path):
    """resolve_generator returns same value with/without models section."""
    from taosmd import generator_profiles as gp
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Without models section
    result1 = gp.resolve_generator(agent=None, fallback="fallback-model", data_dir=str(data_dir))

    # With models section (but no memory_model pin)
    cfg.set_model_role("crystallize", "some-model", data_dir=str(data_dir))
    result2 = gp.resolve_generator(agent=None, fallback="fallback-model", data_dir=str(data_dir))

    # Should be the same (since resolve_generator doesn't use models section)
    assert result1 == result2, f"resolve_generator changed: {result1} vs {result2}"


def test_resolve_model_function(tmp_path):
    """Test the new resolve_model function directly."""
    from taosmd import generator_profiles as gp
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # No config → fallback
    assert gp.resolve_model("crystallize", fallback="qwen3:4b", data_dir=str(data_dir)) == "qwen3:4b"

    # With config
    cfg.set_model_role("crystallize", "custom-model", data_dir=str(data_dir))
    assert gp.resolve_model("crystallize", fallback="qwen3:4b", data_dir=str(data_dir)) == "custom-model"

    # Clear config value → fallback
    cfg.set_model_role("crystallize", "", clear=True, data_dir=str(data_dir))
    assert gp.resolve_model("crystallize", fallback="qwen3:4b", data_dir=str(data_dir)) == "qwen3:4b"

    # Explicit None fallback
    assert gp.resolve_model("crystallize", fallback=None, data_dir=str(data_dir)) is None


def test_reranker_uses_served_data_dir_path(tmp_path, monkeypatch):
    """Through the REAL api.search with a recipe whose reranker is on,
    config cross_encoder_path set in the SERVED data dir (not HOME) ->
    the reranker is constructed with that path (record via monkeypatch of CrossEncoderReranker.__init__ or the session creation)."""
    from taosmd import api as taosmd_api
    from taosmd.cross_encoder import CrossEncoderReranker
    from taosmd import recipes as recipes_module

    # Create served data dir with config
    served_data_dir = tmp_path / "served-data"
    served_data_dir.mkdir()
    home_data_dir = tmp_path / "home-data"
    home_data_dir.mkdir()

    # Put cross-encoder model in served data dir
    served_model_dir = served_data_dir / "models" / "cross-encoder-onnx"
    served_model_dir.mkdir(parents=True)
    (served_model_dir / "model.onnx").write_bytes(b"placeholder")

    # Put a DIFFERENT model in home data dir (should NOT be used)
    home_model_dir = home_data_dir / "models" / "cross-encoder-onnx"
    home_model_dir.mkdir(parents=True)
    (home_model_dir / "model.onnx").write_bytes(b"home-placeholder")

    # Config in served data dir points to served model
    config_path = served_data_dir / "config.json"
    config_path.write_text(json.dumps({
        "models": {
            "cross_encoder_path": "models/cross-encoder-onnx",
            "cross_encoder_provider": "CPUExecutionProvider"
        }
    }))

    # No config in home data dir

    # Monkeypatch CrossEncoderReranker.__init__ to capture the resolved _onnx_path
    captured_path = {}
    original_init = CrossEncoderReranker.__init__

    def capturing_init(self, onnx_path=None, min_confidence=None, *, provider=None, data_dir=None):
        # Call original to let it resolve the path
        original_init(self, onnx_path=onnx_path, min_confidence=min_confidence, provider=provider, data_dir=data_dir)
        # Capture the resolved path
        captured_path["onnx_path"] = self._onnx_path
        captured_path["data_dir"] = data_dir

    monkeypatch.setattr(CrossEncoderReranker, "__init__", capturing_init)

    # Also patch available to True and _load to no-op for the dummy instance
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(CrossEncoderReranker, "_load", lambda self: None)
    monkeypatch.setattr(CrossEncoderReranker, "_score", lambda self, q, r: [0.5] * len(r))

    # Clear stores cache
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    # Create a recipe with reranker enabled (using bge-v2-m3 which triggers CrossEncoderReranker)
    from taosmd.recipes import Recipe
    test_recipe = Recipe(
        id="test-rerank",
        name="test-rerank",
        retrieval={"reranker": "bge-v2-m3", "strategy": "thorough", "limit": 5, "candidate_top_k": 20, "fusion": "boost", "adjacent_neighbors": 0, "graph_expansion": 0, "llm_reranker": False, "late_interaction": False, "colbert_model": "", "embed_model": "minilm-onnx"},
        ingest={},
        generator={},
        librarian={},
    )

    # Mock the read-path resolver to return our test recipe
    def mock_resolve_recipe(agent, data_dir=None):
        return test_recipe, None
    monkeypatch.setattr(recipes_module, "resolve_recipe_in_memory", mock_resolve_recipe)

    # Run search through the real API with served data dir
    import asyncio
    asyncio.run(taosmd_api.search(
        query="test",
        agent="test-agent",
        data_dir=str(served_data_dir),
        limit=5
    ))

    # The reranker should have been constructed with the served data dir's model path
    # A relative configured cross_encoder_path resolves under the served data_dir,
    # never under HOME and never silently replaced by the default.
    assert captured_path["onnx_path"] == str(served_data_dir / "models" / "cross-encoder-onnx"), \
        f"Expected onnx_path={served_data_dir / 'models' / 'cross-encoder-onnx'}, got {captured_path['onnx_path']}"
    assert captured_path["data_dir"] == str(served_data_dir), \
        f"Expected data_dir={served_data_dir}, got {captured_path['data_dir']}"


def test_llm_endpoint_config(tmp_path, monkeypatch):
    """Test get_llm_endpoint and set_llm_endpoint config functions."""
    for _v in ("TAOSMD_LLM_URL", "TAOSMD_LLM_BACKEND", "TAOSMD_EMBED_DEVICE"):
        monkeypatch.delenv(_v, raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # No config → defaults
    endpoint = cfg.get_llm_endpoint(data_dir=str(data_dir))
    assert endpoint is not None
    assert endpoint["url"] == "http://localhost:11434"
    assert endpoint["backend"] == "ollama"

    # Set custom endpoint
    cfg.set_llm_endpoint(url="http://taos-gateway:8000", backend="openai", data_dir=str(data_dir))
    endpoint = cfg.get_llm_endpoint(data_dir=str(data_dir))
    assert endpoint["url"] == "http://taos-gateway:8000"
    assert endpoint["backend"] == "openai"

    # Set only URL
    cfg.set_llm_endpoint(url="http://custom:11434", data_dir=str(data_dir))
    endpoint = cfg.get_llm_endpoint(data_dir=str(data_dir))
    assert endpoint["url"] == "http://custom:11434"
    assert endpoint["backend"] == "openai"  # unchanged

    # Set only backend
    cfg.set_llm_endpoint(backend="ollama", data_dir=str(data_dir))
    endpoint = cfg.get_llm_endpoint(data_dir=str(data_dir))
    assert endpoint["url"] == "http://custom:11434"
    assert endpoint["backend"] == "ollama"

    # Clear → back to defaults
    cfg.set_llm_endpoint(clear=True, data_dir=str(data_dir))
    endpoint = cfg.get_llm_endpoint(data_dir=str(data_dir))
    assert endpoint["url"] == "http://localhost:11434"
    assert endpoint["backend"] == "ollama"

    # Invalid backend
    import pytest
    with pytest.raises(ValueError):
        cfg.set_llm_endpoint(backend="invalid", data_dir=str(data_dir))

    # Clear with no args should fail
    with pytest.raises(ValueError):
        cfg.set_llm_endpoint(data_dir=str(data_dir))


def test_embed_device_config(tmp_path, monkeypatch):
    """Test get_embed_device and set_embed_device config functions."""
    for _v in ("TAOSMD_LLM_URL", "TAOSMD_LLM_BACKEND", "TAOSMD_EMBED_DEVICE"):
        monkeypatch.delenv(_v, raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # No config → default "auto"
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "auto"

    # Set custom device
    cfg.set_embed_device("cpu", data_dir=str(data_dir))
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "cpu"

    cfg.set_embed_device("cuda:0", data_dir=str(data_dir))
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "cuda:0"

    cfg.set_embed_device("cuda:1", data_dir=str(data_dir))
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "cuda:1"

    # Clear → back to auto
    cfg.set_embed_device("auto", clear=True, data_dir=str(data_dir))
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "auto"

    # Invalid device
    import pytest
    with pytest.raises(ValueError):
        cfg.set_embed_device("invalid", data_dir=str(data_dir))

    with pytest.raises(ValueError):
        cfg.set_embed_device("cuda:-1", data_dir=str(data_dir))

    for bad in ("cuda:x", "cuda:", "cuda: 8", "cuda:+8"):
        with pytest.raises(ValueError):
            cfg.set_embed_device(bad, data_dir=str(data_dir))

    # Clear with no device arg should fail
    with pytest.raises(TypeError):
        cfg.set_embed_device(data_dir=str(data_dir))


def test_embed_device_cuda_any_non_negative_index(tmp_path, monkeypatch):
    """cuda:N accepts any non-negative N (not only 0-7): cuda:8 and cuda:15
    are accepted and round-trip through get_embed_device."""
    monkeypatch.delenv("TAOSMD_EMBED_DEVICE", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    for n in ("8", "15"):
        device = f"cuda:{n}"
        cfg.set_embed_device(device, data_dir=str(data_dir))
        assert cfg.get_embed_device(data_dir=str(data_dir)) == device

    cfg.set_embed_device("auto", clear=True, data_dir=str(data_dir))
    assert cfg.get_embed_device(data_dir=str(data_dir)) == "auto"


def test_embed_device_invalid_env_falls_back_to_auto(tmp_path, monkeypatch, caplog):
    """Invalid TAOSMD_EMBED_DEVICE logs a warning naming the bad value and falls back to 'auto'.

    The bad value must never reach SentenceTransformer.
    """
    monkeypatch.setenv("TAOSMD_EMBED_DEVICE", "banana")
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    with caplog.at_level(logging.WARNING):
        assert cfg.get_embed_device(data_dir=str(data_dir)) == "auto"

    assert any(
        "TAOSMD_EMBED_DEVICE" in rec.getMessage() and "banana" in rec.getMessage()
        for rec in caplog.records
    ), f"expected a warning naming 'banana', got: {[r.getMessage() for r in caplog.records]}"


def test_embed_device_invalid_config_falls_back_to_auto(tmp_path, monkeypatch, caplog):
    """Invalid embed_device in config.json logs a warning and falls back to 'auto'."""
    monkeypatch.delenv("TAOSMD_EMBED_DEVICE", raising=False)
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    (data_dir / "config.json").write_text(json.dumps({"embed_device": "botched"}))

    with caplog.at_level(logging.WARNING):
        assert cfg.get_embed_device(data_dir=str(data_dir)) == "auto"

    assert any(
        "botched" in rec.getMessage() for rec in caplog.records
    ), f"expected a warning naming 'botched', got: {[r.getMessage() for r in caplog.records]}"


@pytest.fixture
def reranker_dirs(tmp_path, monkeypatch):
    """``(data_dir, cwd)``: a served data dir with no model, a different working
    directory, and no model reachable through ``$TAOSMD_DIR``."""
    data_dir, cwd = tmp_path / "served", tmp_path / "cwd"
    data_dir.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("TAOSMD_DIR", str(tmp_path / "install"))
    return data_dir, cwd


def _put_model(root):
    root.mkdir(parents=True)
    (root / "model.onnx").write_bytes(b"model")
    return str(root)


def _setup_target(monkeypatch, data_dir):
    """The directory setup would fetch the reranker into."""
    from taosmd import recipes

    targets = []

    def fetch(dest, on_progress):
        targets.append(dest)
        raise RuntimeError("no download in tests")

    monkeypatch.setattr(recipes, "_fetch_reranker_onnx", fetch)
    monkeypatch.setattr(recipes, "_RERANKER_DOWNLOADS", {})
    assert recipes.ensure_reranker_model(data_dir=str(data_dir), block=True) == "error"
    return targets[0]


def test_reranker_setup_and_loader_share_the_data_dir_path(reranker_dirs, monkeypatch):
    from taosmd.cross_encoder import CrossEncoderReranker

    data_dir, _ = reranker_dirs
    expected = str(data_dir / "models" / "cross-encoder-onnx")
    assert CrossEncoderReranker(data_dir=str(data_dir))._onnx_path == expected
    assert _setup_target(monkeypatch, data_dir) == expected


def test_relative_configured_reranker_path_is_under_the_data_dir(reranker_dirs, monkeypatch):
    from taosmd.cross_encoder import CrossEncoderReranker

    data_dir, cwd = reranker_dirs
    (data_dir / "config.json").write_text(
        json.dumps({"models": {"cross_encoder_path": "models/custom"}}))
    # Decoys: neither the working directory nor the default may be picked.
    _put_model(cwd / "models" / "custom")
    _put_model(data_dir / "models" / "cross-encoder-onnx")
    expected = str(data_dir / "models" / "custom")

    absent = CrossEncoderReranker(data_dir=str(data_dir))
    assert (absent._onnx_path, absent.available) == (expected, False)
    assert _setup_target(monkeypatch, data_dir) == expected

    _put_model(data_dir / "models" / "custom")
    present = CrossEncoderReranker(data_dir=str(data_dir))
    assert (present._onnx_path, present.available) == (expected, True)


def test_reranker_search_order_without_config(reranker_dirs, tmp_path):
    from taosmd.generator_profiles import resolve_reranker_path

    data_dir, cwd = reranker_dirs
    leaf = Path("models") / "cross-encoder-onnx"
    for root in (cwd, tmp_path / "install", data_dir):  # weakest first
        expected = _put_model(root / leaf)
        assert os.path.abspath(resolve_reranker_path(data_dir=str(data_dir))) == expected


@pytest.mark.parametrize("present", [True, False])
def test_search_from_another_directory_uses_the_data_dir_reranker(
        reranker_dirs, monkeypatch, present):
    """End to end through api.search: a model under the data dir scores the
    hits; without one, setup is asked for that same directory."""
    import asyncio

    from taosmd import agents, recipes
    from taosmd import api as taosmd_api
    from taosmd.cross_encoder import CrossEncoderReranker

    data_dir, _ = reranker_dirs
    expected = str(data_dir / "models" / "cross-encoder-onnx")
    if present:
        _put_model(data_dir / "models" / "cross-encoder-onnx")
    scored, setups = [], []

    def score(self, query, texts):
        scored.append(self._onnx_path)
        return [0.5] * len(texts)

    async def embed(text, task="search_document"):
        return [1.0] * 8

    monkeypatch.setattr(CrossEncoderReranker, "_load", lambda self: None)
    monkeypatch.setattr(CrossEncoderReranker, "_score", score)
    monkeypatch.setattr(recipes, "ensure_reranker_model",
                        lambda **kw: setups.append(kw["onnx_path"]))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    async def go():
        stores = await taosmd_api._ensure_stores(str(data_dir))
        stores["vector"].embed = embed
        await taosmd_api.ingest("the sky is blue", agent="dave", data_dir=str(data_dir))
        agents.ensure_agent("dave", data_dir=str(data_dir))
        recipes.apply_recipe("dave", "maxsim-rerank-9b", data_dir=str(data_dir))
        return await taosmd_api.search("sky", agent="dave", data_dir=str(data_dir))

    assert asyncio.run(go())
    assert (set(scored), setups) == (({expected}, []) if present else (set(), [expected]))
