"""Storage-format guard: a vector store must not be reopened in a different
mode (dense vs late-interaction vs binary-quant) than it was built in.

The formats are mutually incompatible on disk, so a mismatch must fail loud
with a re-embed instruction rather than silently serve wrong-mode results.
"""

import asyncio
import sys
import types

import numpy as np
import pytest

from taosmd.vector_memory import StoreModeMismatch, VectorMemory


def _build(path, **kwargs):
    vm = VectorMemory(db_path=str(path), embed_mode="qmd", **kwargs)
    asyncio.run(vm.init())
    return vm


@pytest.fixture
def stand_in_onnx(monkeypatch):
    """Fake onnxruntime and tokenizer, so an onnx embedder really loads."""

    def _named(name):
        return types.SimpleNamespace(name=name)

    session = types.SimpleNamespace(
        get_inputs=lambda: [_named("input_ids"), _named("attention_mask")],
        get_outputs=lambda: [_named("sentence_embedding")],
        run=lambda outputs, feed: [np.ones((1, 384), dtype=np.float32)],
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


def test_fresh_store_records_mode(tmp_path):
    vm = _build(tmp_path / "vm.db")
    row = vm._conn.execute("SELECT value FROM store_meta WHERE key='mode'").fetchone()
    assert row["value"] == "late_interaction=0;binary_quant=0;dense_format=f32;embedder=qmd:qmd"
    asyncio.run(vm.close())


def test_switching_embedder_on_existing_store_raises(tmp_path, stand_in_onnx):
    # A store built with one embedder must refuse to open under another
    # (different vector space, stored vectors are meaningless to the new model).
    vm = VectorMemory(db_path=str(tmp_path / "vm.db"), embed_mode="onnx",
                      onnx_path="models/minilm-onnx")
    asyncio.run(vm.init())
    asyncio.run(vm.close())
    with pytest.raises(StoreModeMismatch, match="embedder|incompatible|embedding space"):
        vm2 = VectorMemory(db_path=str(tmp_path / "vm.db"), embed_mode="onnx",
                           onnx_path="models/arctic-embed-s")
        asyncio.run(vm2.init())


def test_legacy_marker_without_embedder_upgrades(tmp_path):
    # A marker written before the embedder component existed must not be
    # rejected; honoured for format and upgraded to the full signature.
    vm = _build(tmp_path / "vm.db")
    vm._conn.execute(
        "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('mode', 'late_interaction=0;binary_quant=0')"
    )
    vm._conn.commit()
    asyncio.run(vm.close())
    vm2 = _build(tmp_path / "vm.db")  # same dense qmd mode, legacy marker present
    row = vm2._conn.execute("SELECT value FROM store_meta WHERE key='mode'").fetchone()
    # Legacy marker upgraded to the full signature MINUS dense_format (0.4.x can still open it).
    assert row["value"] == "late_interaction=0;binary_quant=0;embedder=qmd:qmd"
    asyncio.run(vm2.close())


def test_reopen_same_mode_ok(tmp_path):
    vm = _build(tmp_path / "vm.db")
    asyncio.run(vm.close())
    vm2 = _build(tmp_path / "vm.db")  # same dense mode
    assert vm2._conn is not None
    asyncio.run(vm2.close())


def test_reopen_late_interaction_on_dense_store_raises(tmp_path):
    vm = _build(tmp_path / "vm.db")  # dense
    asyncio.run(vm.close())
    with pytest.raises(StoreModeMismatch, match="incompatible|assumed dense"):
        _build(tmp_path / "vm.db", late_interaction=True,
               colbert_model="answerdotai/answerai-colbert-small-v1")


def test_reopen_binary_quant_on_dense_store_raises(tmp_path):
    vm = _build(tmp_path / "vm.db")
    asyncio.run(vm.close())
    with pytest.raises(StoreModeMismatch):
        _build(tmp_path / "vm.db", binary_quant=True)


def test_legacy_store_with_rows_no_marker_refuses_nondense(tmp_path):
    # Simulate a legacy store: dense rows, then drop the marker.
    vm = _build(tmp_path / "vm.db")
    vm._conn.execute(
        "INSERT INTO vector_memory (text, embedding, created_at) VALUES ('x', '[]', 1.0)"
    )
    vm._conn.execute("DELETE FROM store_meta WHERE key='mode'")
    vm._conn.commit()
    asyncio.run(vm.close())
    # Reopening in a non-dense mode is refused straight away (legacy assumed dense).
    with pytest.raises(StoreModeMismatch, match="assumed dense"):
        _build(tmp_path / "vm.db", binary_quant=True)
    # Reopening dense is fine (legacy assumed dense, matches).
    vm2 = _build(tmp_path / "vm.db")
    asyncio.run(vm2.close())


def test_mismatch_message_names_file_not_parent_dir(tmp_path, stand_in_onnx):
    # Embedder conflict on reopen (first raise site): only the file name may
    # appear in the exception message, never the full store path.
    db = tmp_path / "some" / "deep" / "dir" / "store.db"
    vm = VectorMemory(db_path=str(db), embed_mode="onnx",
                      onnx_path="models/minilm-onnx")
    asyncio.run(vm.init())
    asyncio.run(vm.close())
    with pytest.raises(StoreModeMismatch) as exc:
        asyncio.run(VectorMemory(db_path=str(db), embed_mode="onnx",
                                 onnx_path="models/arctic-embed-s").init())
    msg = str(exc.value)
    assert db.name in msg
    assert str(db) not in msg
    assert str(db.parent) not in msg


def test_mismatch_message_names_file_not_parent_dir_no_marker(tmp_path):
    # Existing rows, no marker, reopened non-dense (second raise site).
    db = tmp_path / "some" / "deep" / "dir" / "store.db"
    vm = VectorMemory(db_path=str(db), embed_mode="qmd")
    asyncio.run(vm.init())
    vm._conn.execute("DELETE FROM store_meta WHERE key='mode'")
    vm._conn.execute(
        "INSERT INTO vector_memory (text, embedding, created_at) VALUES ('x', '[]', 1.0)"
    )
    vm._conn.commit()
    asyncio.run(vm.close())
    with pytest.raises(StoreModeMismatch) as exc:
        asyncio.run(VectorMemory(db_path=str(db), binary_quant=True).init())
    msg = str(exc.value)
    assert db.name in msg
    assert str(db) not in msg
    assert str(db.parent) not in msg
