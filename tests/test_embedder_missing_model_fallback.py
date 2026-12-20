"""Regression tests for missing vs broken ONNX model handling."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch


def _run(coro):
    return asyncio.run(coro)


class _ORTNoSuchFile(Exception):
    pass


_ORTNoSuchFile.__name__ = "NoSuchFile"


class _ORTMockMissing:
    """Mock ORT: raises NoSuchFile only when the model file is missing.

    For a present file it returns a minimal session so the init can proceed past
    the InferenceSession load step in tests that don't exercise the full load.
    """

    def __init__(self):
        self._available_providers = ["CPUExecutionProvider"]
        self.InferenceSession = MagicMock(side_effect=self._raise_missing)
        self.get_available_providers = MagicMock(side_effect=lambda: self._available_providers)
        self.NoSuchFile = _ORTNoSuchFile

    def _raise_missing(self, model_path, providers=None, **kwargs):
        try:
            if Path(model_path).exists():
                sess = MagicMock()
                sess.get_inputs.return_value = []
                sess.get_outputs.return_value = [MagicMock(name="sentence_embedding")]
                return sess
        except Exception:
            pass
        raise self.NoSuchFile(
            f"[ONNXRuntimeError] : 3 : NO_SUCHFILE : Load model from {model_path} failed:Load model {model_path} failed. File doesn't exist"
        )


def _patch_onnxruntime(mock_ort):
    patcher = patch.dict(sys.modules, {"onnxruntime": mock_ort})
    patcher.start()
    return patcher


def _patch_tokenizer():
    import transformers

    mock_tokenizer = MagicMock()
    mock_tokenizer.from_pretrained.return_value = MagicMock()
    patcher = patch.dict(transformers.__dict__, {"AutoTokenizer": mock_tokenizer})
    patcher.start()
    return patcher


def test_missing_model_onnx_degrades_without_exception(tmp_path):
    """A missing default model file is unavailable, not a hard init failure."""
    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    model_dir = tmp_path / "missing-minilm-onnx"
    # intentionally do not create model_dir/model.onnx

    mock_ort = _ORTMockMissing()
    ort_patcher = _patch_onnxruntime(mock_ort)
    tokenizer_patcher = _patch_tokenizer()
    try:
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=str(model_dir),
            data_dir=str(data_dir),
        )
        _run(vm.init())

        assert vm._embed_mode == "qmd"
        assert vm._onnx_session is None
        _run(vm.close())
    finally:
        ort_patcher.stop()
        tokenizer_patcher.stop()


def test_lfs_pointer_model_degrades_with_warning(tmp_path, caplog):
    """An LFS pointer model file degrades with a warning naming the pointer,
    as on master (#634, tests/test_onnx_lfs_pointer.py)."""
    import logging

    from taosmd.vector_memory import VectorMemory

    data_dir = tmp_path / "taosmd"
    data_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:abc123\n"
        "size 123\n"
    )

    mock_ort = _ORTMockMissing()
    ort_patcher = _patch_onnxruntime(mock_ort)
    tokenizer_patcher = _patch_tokenizer()
    try:
        vm = VectorMemory(
            db_path=str(data_dir / "vm.db"),
            embed_mode="onnx",
            onnx_path=str(model_dir),
            data_dir=str(data_dir),
        )
        with caplog.at_level(logging.WARNING, logger="taosmd.vector_memory"):
            _run(vm.init())
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("Git LFS pointer" in m and "model.onnx" in m for m in warnings), warnings
        assert vm._embed_mode == "qmd"
        _run(vm.close())
    finally:
        ort_patcher.stop()
        tokenizer_patcher.stop()
