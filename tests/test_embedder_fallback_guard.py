"""A silent embedder fallback must never write into a store built by another one."""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import sys
import types

import numpy as np
import pytest

from taosmd.vector_memory import StoreModeMismatch, VectorMemory

_BASE = "late_interaction=0;binary_quant=0"
_MINILM = f"{_BASE};dense_format=f32;embedder=minilm-onnx"


class _Response:
    status_code = 200

    def __init__(self, dim):
        self.dim = dim

    def json(self):
        return {"embedding": [0.5] * self.dim}


class _Http:
    """Stand-in QMD server returning vectors of a fixed width."""

    def __init__(self, dim=768):
        self.dim = dim

    async def post(self, *args, **kwargs):
        return _Response(self.dim)


def _model_dir(tmp_path):
    path = tmp_path / "minilm-onnx"
    path.mkdir(exist_ok=True)
    (path / "model.onnx").write_bytes(b"stand-in model")
    return str(path)


def _no_onnxruntime(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)


def _working_onnx(monkeypatch, dim=384):
    """Fake onnxruntime and tokenizer that load and embed ``dim`` wide."""

    def _named(name):
        return types.SimpleNamespace(name=name)

    session = types.SimpleNamespace(
        get_inputs=lambda: [_named("input_ids"), _named("attention_mask")],
        get_outputs=lambda: [_named("sentence_embedding")],
        run=lambda outputs, feed: [np.ones((1, dim), dtype=np.float32)],
    )
    ort = types.ModuleType("onnxruntime")
    ort.InferenceSession = lambda *a, **k: session
    ort.get_available_providers = lambda: ["CPUExecutionProvider"]

    def _tokenize(text, **kwargs):
        ids = np.ones((1, 3), dtype=np.int64)
        return {"input_ids": ids, "attention_mask": ids}

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda path: _tokenize
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def _open(tmp_path, embed_mode="onnx", http=None, **kwargs):
    vm = VectorMemory(
        db_path=str(tmp_path / "vm.db"),
        embed_mode=embed_mode,
        onnx_path=_model_dir(tmp_path) if embed_mode == "onnx" else "",
        data_dir=str(tmp_path),
        **kwargs,
    )
    asyncio.run(vm.init(http_client=http or _Http()))
    return vm


def _f32(dim):
    return base64.b64encode(np.full(dim, 0.25, dtype="<f4").tobytes()).decode("ascii")


def _seed(tmp_path, marker, embeddings):
    """Lay down a store with exactly this marker (None = no marker) and rows."""
    vm = _open(tmp_path, embed_mode="qmd")
    vm._conn.execute("DELETE FROM store_meta WHERE key = 'mode'")
    if marker is not None:
        vm._conn.execute("INSERT INTO store_meta (key, value) VALUES ('mode', ?)", (marker,))
    for i, embedding in enumerate(embeddings):
        vm._conn.execute(
            "INSERT INTO vector_memory (text, embedding, created_at) VALUES (?, ?, ?)",
            (f"seed {i}", embedding, float(i)),
        )
    vm._conn.commit()
    asyncio.run(vm.close())


def _marker(vm):
    row = vm._conn.execute("SELECT value FROM store_meta WHERE key = 'mode'").fetchone()
    return row["value"] if row else None


def _rows(vm):
    return [
        tuple(r)
        for r in vm._conn.execute("SELECT id, text, embedding FROM vector_memory ORDER BY id")
    ]


def _state(tmp_path):
    conn = sqlite3.connect(tmp_path / "vm.db")
    try:
        return (
            conn.execute("SELECT key, value FROM store_meta").fetchall(),
            conn.execute("SELECT id, text, embedding FROM vector_memory").fetchall(),
        )
    finally:
        conn.close()


def test_control_fresh_store_still_falls_back(tmp_path, monkeypatch):
    _no_onnxruntime(monkeypatch)
    vm = _open(tmp_path)
    assert vm._embed_mode == "qmd"
    assert asyncio.run(vm.add("a fresh memory")) > 0
    asyncio.run(vm.close())


def test_fallback_into_minilm_store_is_refused_and_store_untouched(tmp_path, monkeypatch):
    _seed(tmp_path, _MINILM, [_f32(384), _f32(384)])
    before = _state(tmp_path)
    _no_onnxruntime(monkeypatch)
    with pytest.raises(StoreModeMismatch, match=r"install taosmd\[onnx\]"):
        _open(tmp_path)
    assert _state(tmp_path) == before


def test_missing_sentence_transformers_is_refused(tmp_path, monkeypatch):
    marker = f"{_BASE};dense_format=f32;embedder=all-MiniLM-L6-v2"
    _seed(tmp_path, marker, [_f32(384)])
    before = _state(tmp_path)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(StoreModeMismatch, match=r"install taosmd\[onnx\]"):
        _open(tmp_path, embed_mode="local")
    assert _state(tmp_path) == before


def test_fresh_fallback_store_records_the_embedder_in_use(tmp_path, monkeypatch):
    _no_onnxruntime(monkeypatch)
    vm = _open(tmp_path)
    assert _marker(vm) == f"{_BASE};dense_format=f32;embedder=qmd:qmd"
    asyncio.run(vm.close())


def test_empty_fallback_store_opens_once_onnx_is_installed(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _no_onnxruntime(m)
        asyncio.run(_open(tmp_path).close())
    _working_onnx(monkeypatch)
    vm = _open(tmp_path)
    assert vm._embed_mode == "onnx"
    assert _marker(vm) == _MINILM
    asyncio.run(vm.close())


def test_fallback_store_with_rows_is_refused_once_onnx_is_installed(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _no_onnxruntime(m)
        vm = _open(tmp_path)
        asyncio.run(vm.add("written by the fallback embedder"))
        asyncio.run(vm.close())
    _working_onnx(monkeypatch)
    with pytest.raises(StoreModeMismatch, match="embedder"):
        _open(tmp_path)


@pytest.mark.parametrize(
    "marker, encode",
    [
        (_BASE, json.dumps),
        (None, json.dumps),
        (f"{_BASE};dense_format=f32", None),
    ],
    ids=["legacy-marker", "no-marker", "f32-marker-without-embedder"],
)
def test_older_marker_still_opens_and_is_not_poisoned(tmp_path, monkeypatch, marker, encode):
    row = encode([0.25] * 384) if encode else _f32(384)
    _seed(tmp_path, marker, [row])
    with monkeypatch.context() as m:
        _no_onnxruntime(m)
        vm = _open(tmp_path)
        assert "embedder=" not in _marker(vm)
        assert vm._store_is_legacy() is (encode is not None)
        before = _rows(vm)
        with pytest.raises(StoreModeMismatch, match="768.*384"):
            asyncio.run(vm.add("a wider vector"))
        assert _rows(vm) == before
        asyncio.run(vm.close())
    _working_onnx(monkeypatch)
    vm = _open(tmp_path)
    assert "embedder=minilm-onnx" in _marker(vm)
    assert asyncio.run(vm.add("the right width")) > 0
    asyncio.run(vm.close())


@pytest.mark.parametrize("binary_quant", [False, True], ids=["dense", "binary-quant"])
def test_add_refuses_a_vector_of_another_length(tmp_path, binary_quant):
    http = _Http(384)
    vm = _open(tmp_path, embed_mode="qmd", http=http, binary_quant=binary_quant)
    asyncio.run(vm.add("first"))
    before = _rows(vm)
    http.dim = 768
    with pytest.raises(StoreModeMismatch, match="768.*384"):
        asyncio.run(vm.add("second"))
    assert _rows(vm) == before
    http.dim = 384
    assert asyncio.run(vm.add("third")) > 0
    asyncio.run(vm.close())


def test_one_stray_oldest_row_does_not_block_writes(tmp_path):
    marker = f"{_BASE};dense_format=f32;embedder=qmd:qmd"
    _seed(tmp_path, marker, [_f32(8), "not a vector", _f32(384), _f32(384)])
    vm = _open(tmp_path, embed_mode="qmd", http=_Http(384))
    assert asyncio.run(vm.add("normal write")) > 0
    asyncio.run(vm.close())


def test_cleared_store_takes_the_new_length(tmp_path):
    http = _Http(384)
    vm = _open(tmp_path, embed_mode="qmd", http=http)
    asyncio.run(vm.add("first"))
    asyncio.run(vm.add("second"))
    asyncio.run(vm.clear())
    http.dim = 768
    assert asyncio.run(vm.add("after clear")) > 0
    asyncio.run(vm.close())
