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

from taosmd import api, config
from taosmd.collections import CollectionStore, ingest_folder
from taosmd.vector_memory import StoreModeMismatch, VectorMemory, pack_sign_bits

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


class _Embed:
    """Stand-in for ``VectorMemory.embed`` with a settable width."""

    def __init__(self, width):
        self.width = width

    async def __call__(self, text, task="search_document"):
        return [0.5] * self.width["dim"]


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
        db_path=str(tmp_path / "vector-memory.db"),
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
    conn = sqlite3.connect(tmp_path / "vector-memory.db")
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


@pytest.mark.parametrize("marker", [None, _MINILM], ids=["fresh", "empty-minilm"])
def test_fallback_is_recorded_with_its_first_vector_not_at_open(
    tmp_path, monkeypatch, marker
):
    """v0.5.43 refuses a marker naming another embedder before it archives."""
    _seed(tmp_path, marker, [])
    _no_onnxruntime(monkeypatch)
    vm = _open(tmp_path)
    assert _marker(vm) == (marker or f"{_BASE};dense_format=f32")
    assert asyncio.run(vm.add("the first vector")) > 0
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


# -- Through the API, a fallback never stops archiving -------------------------


@pytest.fixture
def api_stores(tmp_path, monkeypatch):
    """A data dir whose configured embedder is MiniLM ONNX, with a clean cache."""
    monkeypatch.setattr(api, "_stores_cache", {})
    monkeypatch.delenv("TAOSMD_ONNX_PATH", raising=False)
    monkeypatch.setenv("TAOSMD_DIR", str(tmp_path / "nowhere"))
    yield tmp_path
    for stores in list(api._stores_cache.values()):
        asyncio.run(stores["vector"].close())


def _install_model(data_dir):
    path = data_dir / "models" / "minilm-onnx"
    path.mkdir(parents=True)
    (path / "model.onnx").write_bytes(b"stand-in model")


def _archived(data_dir):
    stores = asyncio.run(api._ensure_stores(str(data_dir)))
    rows = asyncio.run(stores["archive"].query(event_type="conversation", limit=100))
    return [json.loads(r["data_json"])["content"] for r in rows]


@pytest.mark.parametrize("model_files", [True, False], ids=["no-onnxruntime", "no-model"])
def test_api_fallback_keeps_archiving_and_keyword_search(
    api_stores, monkeypatch, caplog, model_files
):
    old = base64.b64encode(np.full(384, 0.25, dtype="<f4").tobytes()).decode("ascii")
    _seed(api_stores, _MINILM, [old])
    before = _state(api_stores)
    if model_files:
        _install_model(api_stores)
    _no_onnxruntime(monkeypatch)
    data = str(api_stores)

    asyncio.run(api.ingest("the walrus ate a pineapple", agent="a", data_dir=data))
    asyncio.run(
        api.ingest_batch(
            [{"id": "x1", "text": "a heron stole the teapot"}], agent="a", data_dir=data
        )
    )
    hits = asyncio.run(api.search("pineapple walrus", agent="a", data_dir=data))

    assert sorted(_archived(api_stores)) == [
        "a heron stole the teapot",
        "the walrus ate a pineapple",
    ]
    assert any("pineapple" in h["text"] for h in hits), hits
    assert _state(api_stores) == before
    told = [r for r in caplog.records if "install taosmd[onnx]" in r.getMessage()]
    assert len(told) == 1, [r.getMessage() for r in told]


@pytest.mark.parametrize(
    "marker",
    [
        f"{_BASE};dense_format=f32;embedder=arctic-embed-s",
        f"{_BASE};dense_format=f32;embedder=qmd:qmd",
        "late_interaction=1;binary_quant=0;dense_format=none;embedder=minilm-onnx",
    ],
    ids=["another-model", "the-fallback", "another-format"],
)
def test_api_archives_under_a_store_of_another_configuration(
    api_stores, monkeypatch, caplog, marker
):
    _seed(api_stores, marker, [_f32(384)])
    before = _state(api_stores)
    _install_model(api_stores)
    _working_onnx(monkeypatch)
    data = str(api_stores)
    out = asyncio.run(api.ingest("the walrus ate a pineapple", agent="a", data_dir=data))
    hits = asyncio.run(api.search("pineapple walrus", agent="a", data_dir=data))
    assert out["vector_failures"] == 1
    assert _archived(api_stores) == ["the walrus ate a pineapple"]
    assert any("pineapple" in h["text"] for h in hits), hits
    assert _state(api_stores) == before
    assert len(_reindex_advice(caplog)) == 1


def test_api_archives_when_the_model_file_is_broken(api_stores, monkeypatch):
    _seed(api_stores, _MINILM, [_f32(384)])
    before = _state(api_stores)
    _install_model(api_stores)
    _working_onnx(monkeypatch)

    def _broken(*args, **kwargs):
        raise RuntimeError("INVALID_PROTOBUF: Protobuf parsing failed")

    sys.modules["onnxruntime"].InferenceSession = _broken
    data = str(api_stores)
    out = asyncio.run(api.ingest("the walrus ate a pineapple", agent="a", data_dir=data))
    assert out["vector_failures"] == 1
    assert _archived(api_stores) == ["the walrus ate a pineapple"]
    with pytest.raises(StoreModeMismatch, match="Protobuf parsing failed"):
        asyncio.run(api.reindex(agent="a", data_dir=data))
    assert _state(api_stores) == before


# -- A refused vector never loses the archive row, or existing vectors ---------


def test_ingest_keeps_archive_rows_when_vectors_are_refused(api_stores):
    data = str(api_stores)
    stores = asyncio.run(api._ensure_stores(data))

    async def _refuse(text, metadata=None, since=None):
        raise StoreModeMismatch("wrong length")

    stores["vector"].add = _refuse
    one = asyncio.run(api.ingest("first turn", agent="a", data_dir=data))
    batch = asyncio.run(
        api.ingest_batch(
            [{"id": "1", "text": "second turn"}, {"id": "2", "text": "third turn"}],
            agent="a",
            data_dir=data,
        )
    )
    assert one["vector_failures"] == 1
    assert batch["vector_failures"] == 2
    assert len(_archived(api_stores)) == 3


def _populated(data_dir, agents=("a",), dim=8):
    """Stores whose embedder is a settable stand-in, one turn per agent."""
    data = str(data_dir)
    stores = asyncio.run(api._ensure_stores(data))
    width = {"dim": dim}

    stores["vector"].embed = _Embed(width)
    for agent in agents:
        asyncio.run(api.ingest(f"turn from {agent}", agent=agent, data_dir=data))
    return stores["vector"], width


@pytest.mark.parametrize(
    "agents, dim",
    [(("a",), 0), (("a", "b"), 16)],
    ids=["embedder-returns-nothing", "length-clashes-with-rows-that-stay"],
)
def test_reindex_checks_the_embedder_before_clearing(api_stores, agents, dim):
    vmem, width = _populated(api_stores, agents)
    before = _rows(vmem)
    width["dim"] = dim
    with pytest.raises(StoreModeMismatch):
        asyncio.run(api.reindex(agent="a", data_dir=str(api_stores)))
    assert _rows(vmem) == before


def test_reindex_may_change_length_when_every_row_is_replaced(api_stores):
    vmem, width = _populated(api_stores)
    width["dim"] = 16
    out = asyncio.run(api.reindex(agent="a", data_dir=str(api_stores)))
    assert out["readded"] == 1


def test_reindex_on_a_fallback_store_clears_nothing(api_stores, monkeypatch):
    vmem, _ = _populated(api_stores, dim=384)
    asyncio.run(vmem.close())
    api._stores_cache.clear()
    conn = sqlite3.connect(api_stores / "vector-memory.db")
    conn.execute("UPDATE store_meta SET value = ?", (_MINILM,))
    conn.commit()
    conn.close()
    before = _state(api_stores)
    _no_onnxruntime(monkeypatch)
    with pytest.raises(StoreModeMismatch, match=r"install taosmd\[onnx\]"):
        asyncio.run(api.reindex(agent="a", data_dir=str(api_stores)))
    assert _state(api_stores) == before


# -- Collection indexing with vectors off changes nothing -----------------------


@pytest.mark.parametrize(
    "rewrite, delete",
    [(("one.md", "two.md"), ()), (("one.md",), ("two.md",))],
    ids=["full-reindex", "incremental-change-and-delete"],
)
def test_collection_index_with_vectors_off_hides_nothing(api_stores, rewrite, delete):
    source = api_stores / "src"
    source.mkdir()
    (source / "one.md").write_text("The widget frobnicates the sprocket.")
    (source / "two.md").write_text("Configure the flux capacitor.")
    data = str(api_stores)
    config.set_collections_allowed_roots([str(source)], data_dir=data)
    registry = CollectionStore(data)
    col = registry.create(name="docs", kind="docs", source_path=str(source))["id"]
    vmem, _ = _populated(api_stores, agents=())
    asyncio.run(ingest_folder(col, data_dir=data))

    def _recorded():
        row = registry.get(col)
        return registry.file_states(col), row["stats"], row["last_indexed"]

    rows_before = [tuple(r) for r in vmem._conn.execute("SELECT * FROM vector_memory")]
    recorded_before = _recorded()
    for name in rewrite:
        (source / name).write_text(f"Rewritten {name}.")
    for name in delete:
        (source / name).unlink()

    vmem.vectors_disabled = True
    with pytest.raises(StoreModeMismatch, match=r"install taosmd\[onnx\]"):
        asyncio.run(ingest_folder(col, data_dir=data))
    assert [tuple(r) for r in vmem._conn.execute("SELECT * FROM vector_memory")] == rows_before
    assert _recorded() == recorded_before

    vmem.vectors_disabled = False
    stats = asyncio.run(ingest_folder(col, data_dir=data))
    assert stats["files_indexed"] == len(rewrite)
    assert stats["files_deleted"] == len(delete)
    registry.close()


# -- A store the fallback already filled, under a marker naming another one -----

_BQ_MINILM = "late_interaction=0;binary_quant=1;embedder=minilm-onnx"


def _blob(dim, binary_quant=False):
    return pack_sign_bits([0.25] * dim) if binary_quant else _f32(dim)


def _reindex_advice(caplog):
    return [r for r in caplog.records if "taosmd reindex" in r.getMessage()]


@pytest.mark.parametrize("degrade", [False, True], ids=["raising", "degrading"])
@pytest.mark.parametrize("binary_quant", [False, True], ids=["dense", "binary-quant"])
def test_store_filled_by_the_fallback_keeps_vectors_on(
    tmp_path, monkeypatch, caplog, binary_quant, degrade
):
    marker = _BQ_MINILM if binary_quant else _MINILM
    _seed(tmp_path, marker, [_blob(768, binary_quant)] * 2)
    _no_onnxruntime(monkeypatch)
    vm = _open(tmp_path, binary_quant=binary_quant, degrade_on_mismatch=degrade)
    assert vm.vectors_disabled is False
    assert asyncio.run(vm.add("another from the fallback")) > 0
    assert len(asyncio.run(vm.search("another fallback", limit=5))) == 3
    assert _marker(vm) == marker
    assert len(_reindex_advice(caplog)) == 1
    asyncio.run(vm.close())


def test_api_store_filled_by_the_fallback_keeps_vectors_on(
    api_stores, monkeypatch, caplog
):
    _seed(api_stores, _MINILM, [_f32(768)] * 2)
    _no_onnxruntime(monkeypatch)
    data = str(api_stores)
    vmem = asyncio.run(api._ensure_stores(data))["vector"]
    vmem.embed = _Embed({"dim": 768})

    out = asyncio.run(api.ingest("the walrus ate a pineapple", agent="a", data_dir=data))

    assert out.get("vector_failures", 0) == 0
    assert vmem.vectors_disabled is False
    assert len(_rows(vmem)) == 3
    assert any(
        "pineapple" in h["text"] for h in asyncio.run(vmem.search("pineapple"))
    )
    assert _marker(vmem) == _MINILM
    assert len(_reindex_advice(caplog)) == 1


@pytest.mark.parametrize("rows", [0, 2], ids=["empty", "filled-by-the-fallback"])
def test_api_says_vectors_are_off_when_nothing_can_embed(
    api_stores, monkeypatch, caplog, rows
):
    """Model files without onnxruntime: the late fallback has no QMD client."""
    _seed(api_stores, _MINILM, [_f32(768)] * rows)
    _install_model(api_stores)
    _no_onnxruntime(monkeypatch)
    data = str(api_stores)
    out = asyncio.run(api.ingest("the walrus ate a pineapple", agent="a", data_dir=data))
    assert out["vector_failures"] == 1
    assert asyncio.run(api._ensure_stores(data))["vector"].vectors_disabled is True
    told = [r.getMessage() for r in caplog.records if "install taosmd[onnx]" in r.getMessage()]
    assert len(told) == 1 and "are off" in told[0], told


def test_a_new_store_records_its_format_even_when_nothing_can_embed(
    api_stores, monkeypatch
):
    """Rows can still arrive without add(), so it must not stay unmarked."""
    _install_model(api_stores)
    _no_onnxruntime(monkeypatch)
    vm = asyncio.run(api._ensure_stores(str(api_stores)))["vector"]
    assert vm.vectors_disabled is True
    assert _marker(vm) == f"{_BASE};dense_format=f32"


@pytest.mark.parametrize(
    "marker, dims",
    [
        (_MINILM, (768, 768, 384)),
        (f"{_BASE};dense_format=f32;embedder=some-other-model", (768, 768)),
    ],
    ids=["half-repaired", "embedder-of-unknown-length"],
)
def test_fallback_stays_out_unless_every_row_is_provably_its_own(
    tmp_path, monkeypatch, marker, dims
):
    _seed(tmp_path, marker, [_f32(d) for d in dims])
    before = _state(tmp_path)
    _no_onnxruntime(monkeypatch)
    with pytest.raises(StoreModeMismatch, match=r"install taosmd\[onnx\]"):
        _open(tmp_path)
    assert _state(tmp_path) == before


# -- The embedder the marker records can repair the store ----------------------


@pytest.mark.parametrize("binary_quant", [False, True], ids=["dense", "binary-quant"])
def test_recorded_embedder_writes_despite_older_rows(tmp_path, monkeypatch, binary_quant):
    marker = _BQ_MINILM if binary_quant else _MINILM
    _seed(tmp_path, marker, [_blob(768, binary_quant)] * 2)
    _working_onnx(monkeypatch)
    vm = _open(tmp_path, binary_quant=binary_quant)
    assert asyncio.run(vm.add("the right width")) > 0
    asyncio.run(vm.check_can_replace("a"))
    asyncio.run(vm.close())


@pytest.mark.parametrize(
    "marker, encode",
    [(f"{_BASE};dense_format=f32", None), (_BASE, json.dumps), (None, json.dumps)],
    ids=["f32-marker-without-embedder", "legacy-marker", "no-marker"],
)
def test_unnamed_marker_over_other_lengths_stays_refused_after_reopen(
    tmp_path, monkeypatch, marker, encode
):
    _seed(tmp_path, marker, [encode([0.25] * 768) if encode else _f32(768)] * 2)
    _working_onnx(monkeypatch)
    before = _state(tmp_path)
    for _ in range(2):
        with pytest.raises(StoreModeMismatch, match="does not record its embedder"):
            _open(tmp_path)
        assert _state(tmp_path) == before


def test_recorded_embedder_with_an_unexpected_length_is_still_refused(
    tmp_path, monkeypatch
):
    _seed(tmp_path, _MINILM, [_f32(384)])
    _working_onnx(monkeypatch, dim=16)
    vm = _open(tmp_path)
    before = _rows(vm)
    with pytest.raises(StoreModeMismatch, match="16.*384"):
        asyncio.run(vm.add("an odd width"))
    assert _rows(vm) == before
    asyncio.run(vm.close())


def test_search_skips_the_rows_of_the_minority_length(tmp_path, monkeypatch):
    _seed(tmp_path, _MINILM, [_f32(768), _f32(384), _f32(384)])
    _working_onnx(monkeypatch)
    vm = _open(tmp_path)
    hits = asyncio.run(vm.search("seed", limit=10))
    assert sorted(h["text"] for h in hits) == ["seed 1", "seed 2"]
    assert all(-1.01 <= h["similarity"] <= 1.5 for h in hits), hits
    asyncio.run(vm.close())
