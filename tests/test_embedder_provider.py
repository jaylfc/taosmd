"""Tests for ONNX embedder provider configuration (tsk-awwytg).

Validates that the embedder ONNX provider is configurable via the
config models section, with GPU memory limit support and graceful
fallback when the configured provider is unavailable.
"""

import asyncio
import json
import logging
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# onnxruntime is an optional extra; import lazily in mock helper
ort = None
try:
    import onnxruntime as ort  # type: ignore  # noqa: F401
except ImportError:
    pass


def _run(coro):
    return asyncio.run(coro)


def _hashable(value):
    """Make a providers argument (possibly containing dicts) hashable for use
    as a set key."""
    if isinstance(value, dict):
        return frozenset((k, _hashable(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value


class _ORTMock:
    """Mock for onnxruntime that captures InferenceSession calls."""
    def __init__(self):
        self._available_providers = ["CPUExecutionProvider", "CUDAExecutionProvider"]
        self._session_instance = MagicMock()
        self.last_providers = None
        self._raise_on = set()
        self.InferenceSession = MagicMock(side_effect=self._create_session)
        self.get_available_providers = MagicMock(side_effect=lambda: self._available_providers)

    def _create_session(self, model_path, providers=None, **kwargs):
        self.last_providers = providers
        if _hashable(providers) in self._raise_on:
            raise RuntimeError(f"InferenceSession failed for providers {providers!r}")
        return self._session_instance

    def set_available_providers(self, providers):
        self._available_providers = list(providers)

    def raise_on(self, providers):
        """Make ``InferenceSession`` raise for the given provider list(s).

        Each entry is keyed on the exact ``providers`` argument passed to
        ``InferenceSession``, so a test can make the first (configured) attempt
        fail while the CPU retry succeeds, or make both attempts fail.
        """
        for entry in providers:
            self._raise_on.add(_hashable(entry))


def _patch_onnxruntime(mock_ort):
    """Patch onnxruntime module in sys.modules via patch.dict."""
    _patcher = patch.dict(sys.modules, {"onnxruntime": mock_ort})
    _patcher.start()
    return _patcher


def _unpatch_onnxruntime(original_ort):
    """Stop the patch.dict started by _patch_onnxruntime."""
    original_ort.stop()


def _patch_tokenizer():
    """Patch transformers.AutoTokenizer in sys.modules via patch.dict."""
    import transformers
    mock_tokenizer = MagicMock()
    mock_tokenizer.from_pretrained.return_value = MagicMock()
    patcher = patch.dict(transformers.__dict__, {"AutoTokenizer": mock_tokenizer})
    patcher.start()
    return patcher, mock_tokenizer


def _unpatch_tokenizer(original):
    """Stop the patcher started by _patch_tokenizer."""
    original.stop()


def _make_onnx_model_dir(tmp_path, include_model: bool = True) -> str:
    """Create a tmp_path model dir holding a placeholder model.onnx and a
    config.json whose Dense head config declares a 1-dim output, returning
    its path. Tests pass this path as onnx_path so none of them depends on
    the repo-relative default model dir or the cwd."""
    model_dir = tmp_path / "onnx-model"
    model_dir.mkdir(parents=True, exist_ok=True)
    if include_model:
        # Non-empty and not a Git LFS pointer: _is_lfs_pointer must say False.
        (model_dir / "model.onnx").write_bytes(b"placeholder onnx model")
    (model_dir / "modules.json").write_text(
        json.dumps([{"type": "sentence_transformers.models.Dense", "path": "dense"}])
    )
    dense_dir = model_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)
    (dense_dir / "config.json").write_text(json.dumps({"in_features": 384, "out_features": 1}))
    return str(model_dir)


def _configure_onnx_session(mock_ort) -> None:
    """Configure the mocked ONNX session so the load-time probe succeeds:
    the graph exposes sentence_embedding and its first embedding is 1-dim,
    matching the declared output of the fixture model dir."""
    output = MagicMock()
    output.name = "sentence_embedding"
    mock_ort._session_instance.get_outputs.return_value = [output]
    mock_ort._session_instance.run.return_value = [np.array([[0.5]])]


def test_default_is_cpu_without_config(tmp_path):
    """No config -> providers == ['CPUExecutionProvider'] exactly as today."""
    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()
    
    try:
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # The ONNX session should be created with CPUExecutionProvider only
        assert vm._onnx_session is not None
        assert mock_ort.last_providers == ["CPUExecutionProvider"]
        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_configured_cuda_used_when_available(tmp_path, caplog):
    """Config embedder_provider='CUDAExecutionProvider', embedder_gpu_mem_mb=2048,
    available providers include CUDA -> the session gets
    [('CUDAExecutionProvider', {'gpu_mem_limit': 2147483648}), 'CPUExecutionProvider'].
    """
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Set config roles
    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))
    cfg.set_model_role("embedder_gpu_mem_mb", "2048", data_dir=str(data_dir))

    # Mock onnxruntime to capture the providers argument and simulate CUDA available
    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()
    
    try:
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # Check that InferenceSession was called with the expected providers
        providers_arg = mock_ort.last_providers
        assert providers_arg is not None, "InferenceSession not called"
        expected = [
            ("CUDAExecutionProvider", {"gpu_mem_limit": 2147483648}),
            "CPUExecutionProvider",
        ]
        assert providers_arg == expected, f"Expected {expected}, got {providers_arg}"

        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_unavailable_provider_falls_back_to_cpu(tmp_path, caplog):
    """CUDA configured but not available -> CPU only, one warning logged (caplog), no exception."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Set config roles
    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))
    cfg.set_model_role("embedder_gpu_mem_mb", "2048", data_dir=str(data_dir))

    # Mock onnxruntime to simulate CUDA NOT available
    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()
    
    try:
        caplog.set_level(logging.WARNING)
        caplog.clear()
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # Check that InferenceSession was called with CPU only
        providers_arg = mock_ort.last_providers
        assert providers_arg is not None, "InferenceSession not called"
        assert providers_arg == ["CPUExecutionProvider"], f"Expected CPU only, got {providers_arg}"

        # Check that exactly one warning about provider fallback was logged
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING
                    and "Configured ONNX provider" in r.message]
        assert len(warnings) == 1, f"Expected 1 warning about provider fallback, got {len(warnings)}: {[w.message for w in warnings]}"
        assert "CUDAExecutionProvider" in warnings[0].message
        assert "CPUExecutionProvider" in warnings[0].message

        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_provider_not_in_store_marker(tmp_path):
    """The store_meta mode string is identical with and without the provider configured."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Test without provider config
    mock_ort1 = _ORTMock()
    mock_ort1.set_available_providers(["CPUExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort1)
    original_ort1 = _patch_onnxruntime(mock_ort1)
    original_tokenizer1, _ = _patch_tokenizer()
    
    try:
        vm1 = VectorMemory(
            db_path=str(data_dir / "vm1.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
        )
        _run(vm1.init())
        mode1 = vm1._conn.execute("SELECT value FROM store_meta WHERE key='mode'").fetchone()["value"]
        _run(vm1.close())
    finally:
        _unpatch_onnxruntime(original_ort1)
        _unpatch_tokenizer(original_tokenizer1)

    # Test with provider config
    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))
    cfg.set_model_role("embedder_gpu_mem_mb", "2048", data_dir=str(data_dir))

    mock_ort2 = _ORTMock()
    mock_ort2.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    _configure_onnx_session(mock_ort2)
    original_ort2 = _patch_onnxruntime(mock_ort2)
    original_tokenizer2, _ = _patch_tokenizer()
    
    try:
        vm2 = VectorMemory(
            db_path=str(data_dir / "vm2.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm2.init())
        mode2 = vm2._conn.execute("SELECT value FROM store_meta WHERE key='mode'").fetchone()["value"]
        _run(vm2.close())
    finally:
        _unpatch_onnxruntime(original_ort2)
        _unpatch_tokenizer(original_tokenizer2)

    # The mode strings must be identical (provider is a transport, not part of vector space)
    assert mode1 == mode2, f"Mode mismatch: {mode1!r} != {mode2!r}"


def test_ensure_stores_passes_data_dir(tmp_path, caplog):
    """Ensure _ensure_stores passes data_dir to VectorMemory so provider
    config from a non-default data dir is respected.

    After the fix, data_dir=str(path) is passed to VectorMemory, so
    VectorMemory._data_dir is set to the served data dir. Without the fix,
    _data_dir would be None and provider config would be read from the
    default location.
    """
    import taosmd.api as api_mod

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Write config.json with embedder_provider set into the served data dir
    (data_dir / "config.json").write_text(
        json.dumps({"models": {"embedder_provider": "CUDAExecutionProvider"}})
    )

    # Call _ensure_stores - data_dir should be passed to VectorMemory
    stores = _run(api_mod._ensure_stores(data_dir=str(data_dir)))

    # Verify data_dir was stored in the result
    assert stores["data_dir"] == str(data_dir), (
        f"Expected data_dir={str(data_dir)}, got {stores['data_dir']}"
    )

    # Verify VectorMemory received data_dir by checking _data_dir
    vm = stores["vector"]
    assert vm._data_dir == str(data_dir), (
        f"Expected VectorMemory._data_dir={str(data_dir)}, got {vm._data_dir!r}"
    )


def test_gpu_mem_limit_json_int(tmp_path, caplog):
    """JSON int embedder_gpu_mem_mb=2048 should produce gpu_mem_limit 2048*1024*1024.

    Finding 2: embedder_gpu_mem_mb as a JSON integer is silently ignored
    because config.get_model_role returns only non-empty strings. The fix
    adds int acceptance; without it, JSON int 2048 produces no gpu_mem_limit.
    """
    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    # Write config.json with embedder_gpu_mem_mb as JSON integer (not string),
    # WITHOUT calling set_model_role so the raw JSON int is what get_model_role sees.
    config_path = data_dir / "config.json"
    config_path.write_text(
        json.dumps({"models": {"embedder_provider": "CUDAExecutionProvider", "embedder_gpu_mem_mb": 2048}})
    )

    # Mock onnxruntime to capture providers
    mock_ort = _ORTMock()
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()
    try:
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # Check the provider was set with gpu_mem_limit
        providers_arg = mock_ort.last_providers
        assert providers_arg is not None, "InferenceSession not called"
        # gpu_mem_limit should be 2048 * 1024 * 1024 = 2147483648
        # Without the fix, get_model_role only accepts str, so JSON int 2048
        # returns None → no gpu_mem_limit → this assertion FAILS.
        assert any(
            isinstance(p, tuple) and p[0] == "CUDAExecutionProvider"
            and p[1]["gpu_mem_limit"] == 2048 * 1024 * 1024
            for p in providers_arg
        ), f"Expected CUDAExecutionProvider with gpu_mem_limit={2048*1024*1024}, got {providers_arg}"

        _run(vm.close())
    finally:
            _unpatch_onnxruntime(original_ort)
            _unpatch_tokenizer(original_tokenizer)


def test_gpu_mem_limit_rejects_nonpositive(tmp_path, caplog):
    """Parameterized: 0 and negative embedder_gpu_mem_mb values are rejected (no gpu_mem_limit).

    Finding 3: '0' and '-5' are accepted and give gpu_mem_limit 0 / -5242880.
    The fix makes <= 0 values log a warning and be ignored (same as unparseable).
    Without the fix, non-positive values pass through and set gpu_mem_limit.
    """
    from taosmd.vector_memory import VectorMemory

    for val in ["0", "-5", 0, -5]:
        data_dir = tmp_path / "taosmd"
        data_dir.mkdir(parents=True, exist_ok=True)

        # Write config.json with embedder_gpu_mem_mb as the test value.
        # Also set embedder_provider so the gpu_mem_limit code path is exercised.
        config_path = data_dir / "config.json"
        config_path.write_text(
            json.dumps({"models": {"embedder_provider": "CUDAExecutionProvider", "embedder_gpu_mem_mb": val}})
        )

        model_dir = _make_onnx_model_dir(tmp_path)

        # Mock onnxruntime
        mock_ort = _ORTMock()
        _configure_onnx_session(mock_ort)
        original_ort = _patch_onnxruntime(mock_ort)
        original_tokenizer, _ = _patch_tokenizer()
        try:
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            _run(vm.init())

            providers_arg = mock_ort.last_providers
            assert providers_arg is not None, "InferenceSession not called"

            # No gpu_mem_limit should be present for non-positive values
            has_gpu_limit = any(
                isinstance(p, tuple) and p[0] == "CUDAExecutionProvider"
                and "gpu_mem_limit" in p[1]
                for p in providers_arg
            )
            assert not has_gpu_limit, (
                f"Expected no gpu_mem_limit for val={val!r}, "
                f"but got providers: {providers_arg}"
            )

            _run(vm.close())
        finally:
            _unpatch_onnxruntime(original_ort)
            _unpatch_tokenizer(original_tokenizer)


def test_cpu_retry_when_configured_provider_fails(tmp_path, caplog):
    """CUDA configured and available; the CUDA InferenceSession fails and the
    CPU retry with ['CPUExecutionProvider'] succeeds, keeping embed_mode 'onnx'
    with CPU as the last providers used.
    """
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))
    cfg.set_model_role("embedder_gpu_mem_mb", "2048", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    expected = [
        ("CUDAExecutionProvider", {"gpu_mem_limit": 2048 * 1024 * 1024}),
        "CPUExecutionProvider",
    ]
    mock_ort.raise_on([expected])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        caplog.set_level(logging.WARNING)
        caplog.clear()
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # The configured attempt failed and the CPU retry was used
        assert mock_ort.last_providers == ["CPUExecutionProvider"], (
            f"Expected CPU retry, got {mock_ort.last_providers!r}"
        )
        assert vm._embed_mode == "onnx", f"Expected embed_mode onnx, got {vm._embed_mode!r}"

        # Exactly one warning total, naming the configured provider
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1, (
            f"Expected 1 warning, got {len(warnings)}: {[w.getMessage() for w in warnings]}"
        )
        assert "CUDAExecutionProvider" in warnings[0].getMessage()

        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_both_attempts_fail_qmd_fallback_one_warning(tmp_path, caplog):
    """CUDA configured and available; both the CUDA attempt and the CPU retry
    fail, so the store falls back to QMD with exactly one warning naming the
    configured provider and keeping the setup.sh guidance.
    """
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))
    cfg.set_model_role("embedder_gpu_mem_mb", "2048", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    cuda_providers = [
        ("CUDAExecutionProvider", {"gpu_mem_limit": 2048 * 1024 * 1024}),
        "CPUExecutionProvider",
    ]
    mock_ort.raise_on([cuda_providers, ["CPUExecutionProvider"]])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        caplog.set_level(logging.WARNING)
        caplog.clear()
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())

        # Fell back to QMD
        assert vm._embed_mode == "qmd", f"Expected embed_mode qmd, got {vm._embed_mode!r}"

        # Exactly one WARNING record total (not a filtered subset), naming the
        # configured provider and keeping the setup.sh guidance.
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1, (
            f"Expected exactly 1 warning, got {len(warnings)}: {[w.getMessage() for w in warnings]}"
        )
        message = warnings[0].getMessage()
        assert "CUDAExecutionProvider" in message
        assert "scripts/setup.sh" in message

        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_lfs_pointer_degrades_with_warning_naming_it(tmp_path, caplog):
    """A Git-LFS pointer is not re-raised: it warns, naming the pointer, and
    degrades, as on master (#634, tests/test_onnx_lfs_pointer.py)."""
    import logging

    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        with patch("taosmd.vector_memory._is_lfs_pointer", return_value=True):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            mock_ort.InferenceSession.side_effect = RuntimeError("INVALID_PROTOBUF")
            with caplog.at_level(logging.WARNING, logger="taosmd.vector_memory"):
                _run(vm.init())
            warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
            assert any("Git LFS pointer" in m and "model.onnx" in m for m in warnings), warnings
            assert vm._embed_mode == "qmd"
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_structural_onnx_error_without_ort_module_reraised(tmp_path):
    """A structural onnxruntime-named error is re-raised even when ort module
    is not bound in the handler."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    class InvalidProtobuf(Exception):
        pass

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        # Raise before onnxruntime import binds in init(), so ort_mod is None in
        # the handler. The error name still marks it structural.
        with patch("taosmd.generator_profiles.resolve_model", side_effect=InvalidProtobuf("model parse failed")):
            with patch("taosmd.vector_memory._is_lfs_pointer", return_value=False):
                vm = VectorMemory(
                    db_path=str(data_dir / "vm.db"),
                    embed_mode="onnx",
                    onnx_path=model_dir,
                    data_dir=str(data_dir),
                )
                with pytest.raises(InvalidProtobuf, match="model parse failed"):
                    _run(vm.init())
        assert mock_ort.InferenceSession.call_count == 0
        assert vm._embed_mode == "onnx"
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_structural_onnx_runtime_error_reraised_before_cpu_retry(tmp_path):
    """A structural RuntimeError (invalid ONNX model) is re-raised before any CPU retry."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    # Make every InferenceSession attempt fail with a structural model error.
    mock_ort.InferenceSession.side_effect = RuntimeError("Model file is not a valid ONNX model")
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        with patch("taosmd.vector_memory._is_lfs_pointer", return_value=False):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            with pytest.raises(RuntimeError, match="not a valid ONNX model"):
                _run(vm.init())
            # No CPU retry: only the first (configured) attempt happened.
            assert mock_ort.InferenceSession.call_count == 1
            assert vm._embed_mode == "onnx"
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_missing_model_file_degrades_not_raised(tmp_path):
    """A missing model file is unavailable, not structural: init degrades."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path, include_model=False)
    _configure_onnx_session(mock_ort)
    mock_ort.InferenceSession.side_effect = FileNotFoundError("No such file or directory: model.onnx")
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        with patch("taosmd.vector_memory._is_lfs_pointer", return_value=False):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            _run(vm.init())
            assert vm._embed_mode == "qmd"
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_invalid_protobuf_reraised_before_cpu_retry(tmp_path):
    """Invalid protobuf/graph load errors are re-raised before any CPU retry."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)

    class InvalidProtobuf(RuntimeError):
        pass

    mock_ort.InvalidProtobuf = InvalidProtobuf
    mock_ort.InferenceSession.side_effect = InvalidProtobuf("[ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model failed")
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        with patch("taosmd.vector_memory._is_lfs_pointer", return_value=False):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            with pytest.raises(InvalidProtobuf):
                _run(vm.init())
            assert mock_ort.InferenceSession.call_count == 1
            assert vm._embed_mode == "onnx"
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_provider_failure_still_retries_on_cpu(tmp_path, caplog):
    """A provider/init failure (not structural model error) still retries on CPU."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    cuda_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    # Provider-specific failure on CUDA attempt, CPU succeeds.
    def _side_effect(model_path, providers=None, **kwargs):
        mock_ort.last_providers = providers
        if _hashable(providers) == _hashable(cuda_providers):
            raise RuntimeError("CUDAExecutionProvider init failed: no CUDA device")
        return mock_ort._session_instance
    mock_ort.InferenceSession.side_effect = _side_effect
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        caplog.set_level(logging.WARNING)
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())
        assert vm._embed_mode == "onnx"
        assert mock_ort.last_providers == ["CPUExecutionProvider"]
        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_cpu_retry_failure_logs_error(tmp_path, caplog):
    """When CPU retry also fails, the log includes the retry error."""
    from taosmd.vector_memory import VectorMemory
    from taosmd import config as cfg

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    cfg.set_model_role("embedder_provider", "CUDAExecutionProvider", data_dir=str(data_dir))

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider", "CUDAExecutionProvider"])
    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)
    cuda_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    def _side_effect(model_path, providers=None, **kwargs):
        mock_ort.last_providers = providers
        if _hashable(providers) == _hashable(cuda_providers):
            raise RuntimeError("CUDA init failed")
        raise RuntimeError("CPU session also broken")
    mock_ort.InferenceSession.side_effect = _side_effect
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    try:
        caplog.set_level(logging.INFO)
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=model_dir,
            data_dir=str(data_dir),
        )
        _run(vm.init())
        assert vm._embed_mode == "qmd"
        fallback_logs = [r for r in caplog.records if "falling back to QMD remote embeddings" in r.getMessage()]
        assert fallback_logs, f"Expected fallback log, got {[r.getMessage() for r in caplog.records]}"
        assert any("CPU session also broken" in r.getMessage() for r in fallback_logs)
        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_config_resolution_error_falls_back_with_one_warning(tmp_path, caplog):
    """A config resolution error takes the CPU retry with one warning.

    The CPU retry succeeds here (the mock loads), so the embedder stays ONNX.
    Before tsk-iml2ns this ended in QMD only because the retry hit an unbound
    name.
    """
    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider"])
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)

    try:
        caplog.set_level(logging.WARNING)
        caplog.clear()
        with patch("taosmd.generator_profiles.resolve_model", side_effect=RuntimeError("bad config")):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            _run(vm.init())
        assert vm._embed_mode == "onnx"
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1, (
            f"Expected 1 warning, got {len(warnings)}: {[w.getMessage() for w in warnings]}"
        )
        assert "bad config" in warnings[0].getMessage()
        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)


def test_config_resolution_error_still_gets_a_real_cpu_retry(tmp_path, caplog):
    """A config error before the imports must not turn the CPU retry into a
    NameError on unbound ort/AutoTokenizer (tsk-iml2ns): the retry really
    calls InferenceSession, and no 'is not defined' error is logged."""
    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()

    mock_ort = _ORTMock()
    mock_ort.set_available_providers(["CPUExecutionProvider"])
    original_ort = _patch_onnxruntime(mock_ort)
    original_tokenizer, _ = _patch_tokenizer()

    model_dir = _make_onnx_model_dir(tmp_path)
    _configure_onnx_session(mock_ort)

    try:
        caplog.set_level(logging.DEBUG)
        with patch("taosmd.generator_profiles.resolve_model", side_effect=RuntimeError("bad config")):
            vm = VectorMemory(
                db_path=str(data_dir / "vm.db"),
                embed_mode="onnx",
                onnx_path=model_dir,
                data_dir=str(data_dir),
            )
            _run(vm.init())
        assert mock_ort.InferenceSession.call_count >= 1
        assert mock_ort.last_providers == ["CPUExecutionProvider"]
        messages = " ".join(r.getMessage() for r in caplog.records)
        assert "is not defined" not in messages, messages
        assert "cannot access local variable" not in messages, messages
        _run(vm.close())
    finally:
        _unpatch_onnxruntime(original_ort)
        _unpatch_tokenizer(original_tokenizer)
