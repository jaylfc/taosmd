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

import pytest


def _run(coro):
    return asyncio.run(coro)


def test_defaults_unchanged_without_config(tmp_path):
    """No config.json → crystallize/reflect/expand_query_llm use 'qwen3:4b',
    reranker uses 'models/cross-encoder-onnx' and CPU provider."""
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
    # We don't have a model, so available=False, but we can check the constructor defaults
    reranker = CrossEncoderReranker(data_dir=str(data_dir))
    assert reranker._onnx_path == "models/cross-encoder-onnx", f"reranker path: {reranker._onnx_path}"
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
    """Through the REAL api.search with a served data dir whose config sets
    cross_encoder_path: the reranker is constructed with
    <served_data_dir>/<config value> when that models dir exists, otherwise
    it falls back to the relative default "models/cross-encoder-onnx"."""
    from taosmd import api as taosmd_api
    from taosmd.cross_encoder import CrossEncoderReranker
    from taosmd import recipes as recipes_module

    served_data_dir = tmp_path / "served-data"
    served_data_dir.mkdir()
    home_data_dir = tmp_path / "home-data"
    home_data_dir.mkdir()

    config_path = served_data_dir / "config.json"
    config_path.write_text(json.dumps({
        "models": {
            "cross_encoder_path": "models/cross-encoder-onnx",
            "cross_encoder_provider": "CPUExecutionProvider"
        }
    }))

    captured_path = {}
    original_init = CrossEncoderReranker.__init__

    def capturing_init(self, onnx_path=None, min_confidence=None, *, provider=None, data_dir=None):
        original_init(self, onnx_path=onnx_path, min_confidence=min_confidence, provider=provider, data_dir=data_dir)
        captured_path["onnx_path"] = self._onnx_path
        captured_path["data_dir"] = data_dir

    monkeypatch.setattr(CrossEncoderReranker, "__init__", capturing_init)
    monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: True))
    monkeypatch.setattr(CrossEncoderReranker, "_load", lambda self: None)
    monkeypatch.setattr(CrossEncoderReranker, "_score", lambda self, q, r: [0.5] * len(r))
    monkeypatch.setattr(taosmd_api, "_stores_cache", {})

    from taosmd.recipes import Recipe
    test_recipe = Recipe(
        id="test-rerank",
        name="test-rerank",
        retrieval={"reranker": "bge-v2-m3", "strategy": "thorough", "limit": 5, "candidate_top_k": 20, "fusion": "boost", "adjacent_neighbors": 0, "graph_expansion": 0, "llm_reranker": False, "late_interaction": False, "colbert_model": "", "embed_model": "minilm-onnx"},
        ingest={},
        generator={},
        librarian={},
    )

    def mock_resolve_recipe(agent, data_dir=None):
        return test_recipe
    monkeypatch.setattr(recipes_module, "resolve_recipe", mock_resolve_recipe)

    def run_search():
        import asyncio
        asyncio.run(taosmd_api.search(
            query="test",
            agent="test-agent",
            data_dir=str(served_data_dir),
            limit=5
        ))
        return captured_path["onnx_path"], captured_path["data_dir"]

    served_model_dir = served_data_dir / "models" / "cross-encoder-onnx"

    # Case 1: models dir present under the served data dir -> used as-is
    served_model_dir.mkdir(parents=True)
    (served_model_dir / "model.onnx").write_bytes(b"placeholder")

    onnx_path, data_dir = run_search()
    assert onnx_path == str(served_model_dir), f"reranker path: {onnx_path}"
    assert data_dir == str(served_data_dir), f"data_dir: {data_dir}"

    # Case 2: models dir absent under the served data dir -> relative default
    import shutil
    shutil.rmtree(served_data_dir / "models")

    onnx_path, data_dir = run_search()
    assert onnx_path == "models/cross-encoder-onnx", f"reranker path: {onnx_path}"
    assert data_dir == str(served_data_dir), f"data_dir: {data_dir}"


def test_resolve_model_relative_config_absent_keeps_configured(tmp_path):
    """An explicit relative cross_encoder_path that is absent under data_dir is
    kept unchanged, never substituted by the default."""
    from taosmd import generator_profiles as gp
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("cross_encoder_path", "models/custom-ce", data_dir=str(data_dir))
    # No models/custom-ce directory under data_dir.
    assert not (data_dir / "models" / "custom-ce").exists()

    assert gp.resolve_model(
        "cross_encoder_path", fallback="models/cross-encoder-onnx", data_dir=str(data_dir)
    ) == "models/custom-ce"


def test_search_passes_reranker_resolved_path_to_ensure_reranker_model(tmp_path, monkeypatch):
    """Through the REAL api.search with the reranker unavailable, the path given
    to ensure_reranker_model equals the constructed CrossEncoderReranker's
    _onnx_path -- with and without config -- so check, error message and loader
    agree."""
    from taosmd import api as taosmd_api
    from taosmd.cross_encoder import CrossEncoderReranker
    from taosmd import recipes as recipes_module

    def make_recipe():
        from taosmd.recipes import Recipe
        return Recipe(
            id="test-rerank",
            name="test-rerank",
            retrieval={"reranker": "bge-v2-m3", "strategy": "thorough", "limit": 5,
                       "candidate_top_k": 20, "fusion": "boost", "adjacent_neighbors": 0,
                       "graph_expansion": 0, "llm_reranker": False, "late_interaction": False,
                       "colbert_model": "", "embed_model": "minilm-onnx"},
            ingest={},
            generator={},
            librarian={},
        )

    def run(data_dir, config, served_dir_rel=None):
        data_dir.mkdir()
        if config is not None:
            (data_dir / "config.json").write_text(json.dumps(config))
            if served_dir_rel is not None:
                (data_dir / served_dir_rel).mkdir(parents=True)

        captured = {"ensure_path": None, "onnx_path": None}
        original_init = CrossEncoderReranker.__init__

        def capturing_init(self, onnx_path=None, min_confidence=None, *,
                           provider=None, data_dir=None):
            original_init(self, onnx_path=onnx_path, min_confidence=min_confidence,
                          provider=provider, data_dir=data_dir)
            captured["onnx_path"] = self._onnx_path

        def fake_ensure(onnx_path="models/cross-encoder-onnx", on_progress=None,
                        block=False, data_dir=None):
            captured["ensure_path"] = onnx_path
            return "downloading"

        monkeypatch.setattr(CrossEncoderReranker, "__init__", capturing_init)
        monkeypatch.setattr(CrossEncoderReranker, "available", property(lambda self: False))
        monkeypatch.setattr(taosmd_api, "_stores_cache", {})
        monkeypatch.setattr(recipes_module, "ensure_reranker_model", fake_ensure)

        test_recipe = make_recipe()
        monkeypatch.setattr(recipes_module, "resolve_recipe",
                            lambda agent, data_dir=None: test_recipe)

        import asyncio
        asyncio.run(taosmd_api.search(
            query="test", agent="test-agent", data_dir=str(data_dir), limit=5))
        return captured["onnx_path"], captured["ensure_path"]

    # No config -> reranker resolves the relative default.
    onnx_path, ensure_path = run(tmp_path / "no-config", None)
    assert ensure_path == onnx_path == "models/cross-encoder-onnx", (
        f"ensure_path={ensure_path!r} onnx_path={onnx_path!r}")

    # With config -> reranker resolves the configured (served) path. The served
    # dir exists under data_dir, so _onnx_path is <data_dir>/models/custom-ce,
    # while the old defaulted call passed the relative default.
    served = "models/custom-ce"
    onnx_path, ensure_path = run(tmp_path / "with-config",
                                 {"models": {"cross_encoder_path": served,
                                             "cross_encoder_provider": "CPUExecutionProvider"}},
                                 served_dir_rel=served)
    assert ensure_path == onnx_path, f"ensure_path={ensure_path!r} onnx_path={onnx_path!r}"
