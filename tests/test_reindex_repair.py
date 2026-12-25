"""Repairing a store another embedder wrote: nothing hidden returns, nothing is lost."""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
import threading
import urllib.request
import weakref

import httpx
import pytest

from taosmd import admin, api, cli, config, http_server, vector_memory
from taosmd.agents import AgentRegistry
from taosmd.collections import CollectionStore, ingest_folder
from taosmd.vector_memory import StoreModeMismatch, VectorMemory, process_vector_state

from .test_embedder_fallback_guard import (
    _BASE,
    _MINILM,
    _Http,
    _f32,
    _install_model,
    _marker,
    _no_onnxruntime,
    _state,
    _working_onnx,
)

_QMD = f"{_BASE};dense_format=f32;embedder=qmd:qmd"


class _Client(_Http):
    async def aclose(self):
        pass


def run(coro):
    return asyncio.run(coro)


class _Install:
    """One data dir, opened again and again as separate process starts would."""

    def __init__(self, path):
        self.path = path
        self.data = str(path)

    def close(self):
        for stores in api._stores_cache.values():
            run(stores["vector"].close())
            run(stores["archive"].close())
        api._stores_cache.clear()

    def open(self):
        self.close()
        return self.vmem()

    def vmem(self):
        return run(api._ensure_stores(self.data))["vector"]

    def ingest(self, text, agent="a", **kwargs):
        return run(api.ingest(text, agent=agent, data_dir=self.data, **kwargs))

    def reindex(self, agent="a"):
        return run(api.reindex(agent=agent, data_dir=self.data))

    def reconcile(self, agent="a", repair=False):
        return run(api.reconcile(agent=agent, data_dir=self.data, repair=repair))

    def admin_args(self):
        return {"data_dir": self.data, "stores": run(api._ensure_stores(self.data))}

    def found(self):
        """Every text vector search returns."""
        return sorted(h["text"] for h in run(self.vmem().search("anything", limit=50)))

    def rows(self):
        """``{text: (vector length, hidden)}``; fails on a doubled text."""
        rows = self.vmem()._conn.execute(
            "SELECT text, embedding, valid_to FROM vector_memory"
        ).fetchall()
        out = {
            r["text"]: (len(base64.b64decode(r["embedding"])) // 4, r["valid_to"] is not None)
            for r in rows
        }
        assert len(out) == len(rows), [r["text"] for r in rows]
        return out


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_stores_cache", {})
    # /health reports the worst store open in the process, and tests that ran
    # earlier leave some open.
    monkeypatch.setattr(vector_memory, "_OPEN_STORES", weakref.WeakSet())
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    monkeypatch.delenv("TAOSMD_ONNX_PATH", raising=False)
    monkeypatch.setenv("TAOSMD_DIR", str(tmp_path / "nowhere"))
    _no_onnxruntime(monkeypatch)
    inst = _Install(tmp_path / "data")
    inst.path.mkdir()
    yield inst
    inst.close()


def _model_arrives(install, monkeypatch):
    _install_model(install.path)
    _working_onnx(monkeypatch)
    return install.open()


def _set_marker(install, marker):
    conn = install.vmem()._conn
    conn.execute("UPDATE store_meta SET value = ? WHERE key = 'mode'", (marker,))
    conn.commit()


def _advice(caplog):
    out = [r.getMessage() for r in caplog.records if "taosmd reindex" in r.getMessage()]
    caplog.clear()
    return out


# -- The whole life of an install that started without the model ----------------


def test_an_install_without_the_model_works_then_moves_to_it(install, monkeypatch, caplog):
    for n in (1, 2, 3):
        install.open()
        assert install.ingest(f"a turn without the model, number {n}").get("vector_failures", 0) == 0
        assert len(install.found()) == n
    install.ingest("a turn that belongs to agent b", agent="b")
    run(api.supersede_vectors("without the model, number 1", agent="a", data_dir=install.data))
    assert _marker(install.vmem()) == _QMD
    assert _advice(caplog) == []

    vmem = _model_arrives(install, monkeypatch)
    assert vmem.vectors_disabled is True
    assert install.ingest("archived while vectors are off")["vector_failures"] == 1
    (told,) = _advice(caplog)
    assert told.index("stop taOSmd") < told.index("taosmd reindex") < told.index("start taOSmd")

    # What the message says: reindex each agent, then start again.
    assert install.reindex("a")["reindexed_ok"] is True
    assert install.reindex("b")["reindexed_ok"] is True
    vmem = install.open()
    assert _advice(caplog) == []
    assert vmem.vectors_disabled is False
    assert process_vector_state() == "on"
    assert _marker(vmem) == _MINILM
    assert install.rows() == {
        "a turn without the model, number 1": (384, True),
        "a turn without the model, number 2": (384, False),
        "a turn without the model, number 3": (384, False),
        "archived while vectors are off": (384, False),
        "a turn that belongs to agent b": (384, False),
    }
    assert "a turn without the model, number 1" not in install.found()
    assert install.ingest("a turn after the repair").get("vector_failures", 0) == 0


def test_each_agent_still_to_do_is_named_until_it_is_done(install, monkeypatch, caplog):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    install.ingest("one from c", agent="c")
    _model_arrives(install, monkeypatch)
    _advice(caplog)

    install.reindex("a")
    assert install.vmem().vectors_disabled is False
    assert process_vector_state() == "reindex_needed"
    install.open()
    (told,) = _advice(caplog)
    assert "2 agent(s)" in told and "b, c" in told
    assert install.reconcile("a")["other_length"] == 0
    assert install.reconcile("b")["other_length"] == 1

    install.reindex("b")
    install.reindex("c")
    install.open()
    assert _advice(caplog) == []
    assert {n for n, _ in install.rows().values()} == {384}


def test_a_model_of_unknown_length_can_repair_agent_by_agent(install, monkeypatch):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    (install.path / "config.json").write_text(
        json.dumps({"vector_memory": {"embed_model": "my-model"}})
    )
    model = install.path / "models" / "my-model"
    model.mkdir(parents=True)
    (model / "model.onnx").write_bytes(b"stand-in model")
    _working_onnx(monkeypatch, dim=512)
    install.open()
    install.reindex("a")
    install.open()
    assert install.ingest("another from a").get("vector_failures", 0) == 0
    assert install.reconcile("b")["other_length"] == 1
    install.reindex("b")
    assert {n for n, _ in install.rows().values()} == {512}


# -- What was hidden stays hidden ----------------------------------------------


def _hide_by_supersede(install):
    install.ingest("my daughter lives at 12 Old Street in Leeds")
    install.ingest("my daughter lives at 9 New Road in York")
    run(api.supersede_vectors("12 Old Street", agent="a", data_dir=install.data))
    return "a", {"my daughter lives at 12 Old Street in Leeds"}


def _hide_without_archive_id(install):
    agent, hidden = _hide_by_supersede(install)
    conn = install.vmem()._conn
    conn.execute(
        "UPDATE vector_memory SET metadata_json = json_remove(metadata_json, '$.archive_span_id')"
    )
    conn.commit()
    return agent, hidden


def _hide_by_archiving_the_shelf(install):
    AgentRegistry(install.data).register_agent("a")
    install.ingest("a turn on the shelf")
    install.ingest("another turn on the shelf")
    out = run(admin.shelf_archive("a", **install.admin_args()))
    assert out["rows_hidden"] == 2
    return "a", {"a turn on the shelf", "another turn on the shelf"}


def _hide_by_indexing_a_changed_file(install):
    source = install.path / "src"
    source.mkdir()
    (source / "one.md").write_text("The old text of the document.")
    config.set_collections_allowed_roots([str(source)], data_dir=install.data)
    registry = CollectionStore(install.data)
    col = registry.create(name="docs", kind="docs", source_path=str(source))["id"]
    registry.close()
    run(ingest_folder(col, data_dir=install.data))
    (source / "one.md").write_text("The new text of the document, rewritten.")
    run(ingest_folder(col, data_dir=install.data))
    return col, {t for t, (_, hidden) in install.rows().items() if hidden}


@pytest.mark.parametrize(
    "hide",
    [
        _hide_by_supersede,
        _hide_without_archive_id,
        _hide_by_archiving_the_shelf,
        _hide_by_indexing_a_changed_file,
    ],
)
def test_reindex_keeps_hidden_rows_hidden(install, monkeypatch, hide):
    agent, hidden = hide(install)
    listed = run(api.list_hidden_vectors(data_dir=install.data))
    visible = {t for t, (_, gone) in install.rows().items() if not gone}
    assert hidden and {r["text"] for r in listed} == hidden
    _model_arrives(install, monkeypatch)

    for _ in range(2):  # safe to run again
        out = install.reindex(agent)
        assert out["reindexed_ok"] is True and out["kept_hidden"] == len(hidden)
        assert install.rows() == {
            **{t: (384, True) for t in hidden},
            **{t: (384, False) for t in visible},
        }
        assert run(api.list_hidden_vectors(data_dir=install.data)) == listed
        assert install.found() == sorted(visible)
        assert install.reconcile(agent, repair=True)["missing"] == 0

    if hide is _hide_by_archiving_the_shelf:
        assert run(admin.shelf_unarchive("a", **install.admin_args()))["rows_restored"] == 2
    else:
        run(api.restore_vectors([r["id"] for r in listed], data_dir=install.data))
    assert install.found() == sorted(hidden | visible)


def test_reindex_with_the_same_embedder_does_not_bring_hidden_rows_back(
    install, monkeypatch
):
    _model_arrives(install, monkeypatch)
    _, hidden = _hide_by_supersede(install)
    before = install.rows()
    assert install.reindex("a")["reindexed_ok"] is True
    assert install.rows() == before
    assert install.found() == ["my daughter lives at 9 New Road in York"]


def test_a_vector_deleted_after_a_reindex_is_really_restored(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest("turn one")
    install.ingest("turn two")
    install.reindex("a")
    conn = install.vmem()._conn
    conn.execute("DELETE FROM vector_memory WHERE text = 'turn one'")
    conn.commit()
    assert install.reconcile("a", repair=True)["readded"] == 1
    assert set(install.rows()) == {"turn one", "turn two"}


def _token_embed(self, dim):
    async def _embed(text, task="search_document"):
        return [[0.5] * dim, [0.25] * dim]

    return _embed


@pytest.mark.parametrize("fmt", ["legacy-json", "binary-quant", "late-interaction"])
def test_hidden_rows_are_rewritten_in_the_format_of_the_store(tmp_path, fmt):
    kwargs = {"binary-quant": {"binary_quant": True}, "late-interaction": {"late_interaction": True}}
    vm = VectorMemory(
        db_path=str(tmp_path / "vm.db"), embed_mode="qmd", data_dir=str(tmp_path), **kwargs.get(fmt, {})
    )
    http = _Http(16)
    run(vm.init(http_client=http))
    if fmt == "legacy-json":
        vm._conn.execute("UPDATE store_meta SET value = ?", (f"{_BASE};embedder=qmd:qmd",))
    if fmt == "late-interaction":
        vm.embed_tokens = _token_embed(vm, 384)
    keep = run(vm.add("a hidden row", {"agent": "a"}))
    run(vm.supersede(keep))
    before = vm._conn.execute("SELECT * FROM vector_memory").fetchone()
    vm._conn.execute("UPDATE vector_memory SET embedding = 'stale'")
    run(vm.begin_reindex("a"))
    assert tuple(vm._conn.execute("SELECT * FROM vector_memory").fetchone()) == tuple(before)
    run(vm.close())


# -- Refusals change nothing ---------------------------------------------------


def test_reindex_is_refused_while_the_model_is_still_missing(install, capsys):
    _hide_by_supersede(install)
    _set_marker(install, _MINILM)
    install.open()
    before = _state(install.path)
    with pytest.raises(StoreModeMismatch, match=r"Install taosmd\[onnx\].*Nothing was cleared"):
        install.reindex()
    assert _state(install.path) == before
    assert cli.main(["--data-dir", install.data, "reindex", "--agent", "a"]) == 1
    assert "REFUSED" in capsys.readouterr().err


def test_two_embedders_of_one_length_are_never_mixed(install, monkeypatch):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    install.close()
    conn = sqlite3.connect(install.path / "vector-memory.db")
    conn.execute("UPDATE vector_memory SET embedding = ?", (_f32(384),))
    conn.execute(
        "UPDATE store_meta SET value = ?", (_QMD.replace("qmd:qmd", "arctic-embed-s"),)
    )
    conn.commit()
    conn.close()
    before = _state(install.path)
    _model_arrives(install, monkeypatch)
    with pytest.raises(StoreModeMismatch, match="arctic-embed-s"):
        install.reindex("a")
    assert _state(install.path) == before

    # With no other agent's rows left there is nothing to mix.
    conn = install.vmem()._conn
    conn.execute("DELETE FROM vector_memory WHERE text = 'one from b'")
    conn.commit()
    assert install.reindex("a")["reindexed_ok"] is True
    assert _marker(install.open()) == _MINILM
    assert install.found() == ["one from a"]


def test_another_format_is_rebuilt_only_when_no_other_rows_stay(install, monkeypatch):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    _set_marker(install, "late_interaction=1;binary_quant=0;dense_format=none;embedder=minilm-onnx")
    _model_arrives(install, monkeypatch)
    before = _state(install.path)
    with pytest.raises(StoreModeMismatch, match="another storage format"):
        install.reindex("a")
    assert _state(install.path) == before

    conn = install.vmem()._conn
    conn.execute("DELETE FROM vector_memory WHERE text = 'one from b'")
    conn.commit()
    assert install.reindex("a")["reindexed_ok"] is True
    assert _marker(install.open()) == _MINILM
    assert install.found() == ["one from a"]


def test_a_failure_before_the_clear_changes_nothing(install, monkeypatch):
    _hide_by_supersede(install)
    vmem = _model_arrives(install, monkeypatch)
    before = _state(install.path)
    real = vmem.embed

    async def _fails_on_the_hidden_row(text, task="search_document"):
        return [] if "Old Street" in text else await real(text, task)

    vmem.embed = _fails_on_the_hidden_row
    with pytest.raises(StoreModeMismatch, match="nothing was cleared"):
        install.reindex()
    assert _state(install.path) == before


# -- Cut short -----------------------------------------------------------------


@pytest.mark.parametrize("finish", ["reindex", "reconcile"])
def test_a_reindex_cut_short_is_reported_until_finished(install, monkeypatch, caplog, finish):
    for n in range(4):
        install.ingest(f"turn number {n}")
    _hide_by_supersede(install)
    _model_arrives(install, monkeypatch)
    _advice(caplog)

    real, calls = api._add_vector, []

    async def _crash(vmem, text, meta, *args):
        calls.append(text)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return await real(vmem, text, meta, *args)

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _crash)
        with pytest.raises(KeyboardInterrupt):
            install.reindex()

    install.open()
    (told,) = _advice(caplog)
    assert "did not finish" in told
    assert process_vector_state() == "rebuild_unfinished"
    assert install.reconcile()["unfinished"] is True

    if finish == "reindex":
        assert install.reindex()["reindexed_ok"] is True
    else:
        assert install.reconcile(repair=True)["unfinished"] is False
    assert process_vector_state() == "on"
    install.open()
    assert _advice(caplog) == []
    rows = install.rows()
    assert len(rows) == 6
    assert [t for t, (_, hidden) in rows.items() if hidden] == [
        "my daughter lives at 12 Old Street in Leeds"
    ]


def _shared_rows(install):
    """``(project, hidden)`` of every row with the words both projects have."""
    return sorted(
        (r["project"], r["valid_to"] is not None)
        for r in install.vmem()._conn.execute(
            "SELECT json_extract(metadata_json, '$.project') AS project, valid_to "
            "FROM vector_memory WHERE text = 'the same words'"
        )
    )


def _same_words_in_two_projects(install, case):
    """One hidden row, and which archived turn is its own is known only for
    ``archive ids``."""
    install.ingest("the same words", project="p1")
    vmem = install.vmem()
    if case == "added directly":
        run(vmem.add("the same words", metadata={"agent": "a", "project": "p2"}))
    else:
        install.ingest("the same words", project="p2")
    install.ingest("another turn", project="p1")
    if case == "older than archive ids":
        vmem._conn.execute(
            "UPDATE vector_memory SET metadata_json = "
            "json_remove(metadata_json, '$.archive_span_id')"
        )
    vmem._conn.execute(
        "UPDATE vector_memory SET valid_to = 1 WHERE text = 'the same words' "
        "AND json_extract(metadata_json, '$.project') = 'p2'"
    )
    vmem._conn.commit()
    return vmem


@pytest.mark.parametrize(
    "case, sure",
    [("added directly", False), ("older than archive ids", False), ("archive ids", True)],
)
def test_reconcile_after_a_reindex_cut_short_does_not_guess(install, monkeypatch, case, sure):
    vmem = _same_words_in_two_projects(install, case)
    before = _shared_rows(install)
    assert before == [("p1", False), ("p2", True)]

    async def _crash(vmem, text, meta, *args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _crash)
        with pytest.raises(KeyboardInterrupt):
            install.reindex()
    assert _shared_rows(install) == [("p2", True)]

    for _ in range(2):  # and again, it changes nothing
        out = install.reconcile(repair=True)
        assert _shared_rows(install) == (before if sure else [("p2", True)])
        assert out["unfinished"] is not sure
        assert vmem.reindex_needed("a")["unfinished"] is not sure
        assert "another turn" in install.found()

    assert install.reindex()["reindexed_ok"] is True
    assert _shared_rows(install) == before
    assert install.reconcile(repair=True)["unfinished"] is False
    assert process_vector_state() == "on"


def test_reconcile_leaves_the_turn_of_an_old_hidden_row_to_reindex(install, monkeypatch):
    """Said once only: the row is that turn's own, but nothing in it says so."""
    _hide_without_archive_id(install)
    before = install.rows()

    async def _crash(vmem, text, meta, *args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _crash)
        with pytest.raises(KeyboardInterrupt):
            install.reindex()

    assert install.reconcile(repair=True)["unfinished"] is True
    assert install.rows() == before  # every turn has its row, the hidden one too
    assert install.reindex()["reindexed_ok"] is True
    assert install.rows() == before
    assert install.reconcile()["unfinished"] is False


def test_reconcile_with_no_reindex_cut_short_still_adds_a_turn_with_the_same_words(install):
    _same_words_in_two_projects(install, "older than archive ids")
    run(
        run(api._ensure_stores(install.data))["archive"].record(
            "conversation", {"content": "the same words"}, agent_name="a", project="p3"
        )
    )
    out = install.reconcile(repair=True)
    assert (out["missing"], out["readded"], out["unfinished"]) == (1, 1, False)
    assert _shared_rows(install) == [("p1", False), ("p2", True), ("p3", False)]


# -- Another process at the same time ------------------------------------------


def _second_process(install, **kwargs):
    vmem = VectorMemory(
        db_path=str(install.path / "vector-memory.db"),
        embed_mode="onnx",
        onnx_path=str(install.path / "models" / "minilm-onnx"),
        data_dir=install.data,
        degrade_on_mismatch=True,
        **kwargs,
    )
    run(vmem.init())
    return vmem


def _archive_only(install, text):
    """The first half of an ingest: the archive row and the vector's metadata."""
    archive = run(api._ensure_stores(install.data))["archive"]
    span = run(
        archive.record("conversation", {"role": "user", "content": text}, agent_name="a")
    )
    return {"agent": "a", "archive_span_id": span}


@pytest.mark.parametrize("vector_written", ["before-the-clear", "during-the-rebuild", "after"])
def test_a_turn_stored_during_a_reindex_is_neither_lost_nor_doubled(
    install, monkeypatch, vector_written
):
    _model_arrives(install, monkeypatch)
    install.ingest("turn one")
    install.ingest("turn two")
    other = _second_process(install)
    vmem = install.vmem()
    late = {}

    real_begin, real_add = vmem.begin_reindex, api._add_vector

    async def _begin(agent, turns):
        # The other process archives a turn after reindex first read the archive.
        archive = api._stores_cache[install.data]["archive"]
        span = await archive.record(
            "conversation", {"role": "user", "content": "a late turn"}, agent_name="a"
        )
        late.update({"agent": "a", "archive_span_id": span})
        if vector_written == "before-the-clear":
            await other.add("a late turn", late)
        return await real_begin(agent, turns)

    async def _add(target, text, meta, *args):
        out = await real_add(target, text, meta, *args)
        if vector_written == "during-the-rebuild" and text == "turn one":
            await other.add("a late turn", late)
        return out

    monkeypatch.setattr(vmem, "begin_reindex", _begin)
    monkeypatch.setattr(api, "_add_vector", _add)
    assert install.reindex()["reindexed_ok"] is True
    if vector_written == "after":
        assert run(other.add("a late turn", late)) > 0
    assert set(install.rows()) == {"turn one", "turn two", "a late turn"}

    # Ordinary turns after it are stored as ever.
    assert install.ingest("turn three").get("vector_failures", 0) == 0
    assert len(install.rows()) == 4
    run(other.close())


def test_a_process_on_the_fallback_cannot_write_into_a_repaired_store(install, monkeypatch):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    _install_model(install.path)
    for marker in (_QMD, _MINILM):
        _set_marker(install, marker)
        with monkeypatch.context() as m:
            _no_onnxruntime(m)
            stale = VectorMemory(
                db_path=str(install.path / "vector-memory.db"),
                embed_mode="qmd",
                requested_embed_mode="onnx",
                onnx_path=str(install.path / "models" / "minilm-onnx"),
                data_dir=install.data,
                degrade_on_mismatch=True,
            )
            run(stale.init(http_client=_Http(768)))
            row = run(stale.add("written before the repair", {"agent": "b"}))
            assert row > 0
            stale._conn.execute("DELETE FROM vector_memory WHERE id = ?", (row,))
            stale._conn.commit()
        with monkeypatch.context() as m:
            _working_onnx(m)
            install.open()
            assert install.reindex("a")["reindexed_ok"] is True
        before = install.rows()
        assert run(stale.add("written after the repair", {"agent": "b"})) == -1
        assert stale.vector_state == "off"
        assert install.rows() == before
        run(stale.close())
        # Back to the start for the second marker.
        conn = install.vmem()._conn
        conn.execute("UPDATE vector_memory SET embedding = ?", (_f32(768),))
        conn.execute("DELETE FROM store_meta WHERE key != 'mode'")
        conn.commit()


def test_health_shows_the_vector_state(install, monkeypatch):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    _model_arrives(install, monkeypatch)
    install.reindex("a")
    install.close()
    httpd = http_server.make_server("127.0.0.1", 0, data_dir=install.data)
    httpd.service_loop.run(api._ensure_stores(install.data))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{httpd.server_address[1]}/health", timeout=10
        ) as resp:
            body = json.loads(resp.read())
    finally:
        httpd.shutdown()
        httpd.server_close()
        stores = api._stores_cache.pop(install.data)
        httpd.service_loop.run(stores["vector"].close())
        httpd.service_loop.run(stores["archive"].close())
        httpd.service_loop.close()
    assert body["status"] == "ok"
    assert body["vectors"] == "reindex_needed"


@pytest.mark.parametrize("hidden", ["p1", "p2"])
@pytest.mark.parametrize("forgot", [(), ("hidden",), ("hidden", "visible")], ids=str)
def test_an_old_hidden_row_is_matched_within_its_project(install, monkeypatch, forgot, hidden):
    """The same words in two projects, one of them hidden, in rows older than
    archive ids. ``forgot`` rows do not record their project either."""
    for project in ("p1", "p2"):
        install.ingest("the same words", project=project)
    _model_arrives(install, monkeypatch)
    conn = install.vmem()._conn
    conn.execute(
        "UPDATE vector_memory SET metadata_json = json_remove(metadata_json, '$.archive_span_id')"
    )
    is_hidden = "json_extract(metadata_json, '$.project') = ?"
    conn.execute(f"UPDATE vector_memory SET valid_to = 1 WHERE {is_hidden}", (hidden,))
    for state in forgot:
        conn.execute(
            "UPDATE vector_memory SET metadata_json = json_remove(metadata_json, '$.project') "
            f"WHERE valid_to IS {'NOT ' if state == 'hidden' else ''}NULL"
        )
    conn.commit()

    def _state():
        return sorted(
            (r["project"] or "", r["valid_to"] is not None)
            for r in conn.execute(
                "SELECT json_extract(metadata_json, '$.project') AS project, valid_to "
                "FROM vector_memory"
            )
        )

    before = _state()
    for _ in range(2):  # and again, it changes nothing
        out = install.reindex("a")
        assert (out["reindexed_ok"], out["kept_hidden"]) == (True, 1)
        assert _state() == before
        assert len(install.found()) == 1  # both rows have the new length
        assert install.vmem()._other_length_agents() == ({}, 0)
    assert install.reconcile("a", repair=True)["readded"] == 0


# -- Words that several turns share, hidden by an early version ----------------

_X = "the same words"
_T0 = 1000.0


def _build(
    install, projects, *, gone=(), old=(), hide=(), noproject=(), hidden_directly=None
):
    """One turn with the same words per project, then the rows edited as an early
    version would have left them. The numbers are turn positions: ``gone`` have
    no vector, ``old`` no archive id, ``hide`` are hidden, ``noproject`` rows
    record no project. ``hidden_directly`` is the project of a hidden row that
    never had a turn."""
    for n, project in enumerate(projects):
        install.ingest(_X, project=project, timestamp=_T0 + n)
    conn = install.vmem()._conn
    if hidden_directly is not None:
        meta = {"agent": "a", "project": hidden_directly, "timestamp": _T0 + 9}
        row_id = run(install.vmem().add(_X, meta))
        conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (row_id,))
    ids = [r[0] for r in conn.execute("SELECT id FROM vector_memory ORDER BY id")]
    for n in old:
        conn.execute(
            "UPDATE vector_memory SET metadata_json = "
            "json_remove(metadata_json, '$.archive_span_id') WHERE id = ?",
            (ids[n],),
        )
    for n in hide:
        conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (ids[n],))
    for n in noproject:
        conn.execute(
            "UPDATE vector_memory SET metadata_json = "
            "json_remove(metadata_json, '$.project') WHERE id = ?",
            (ids[n],),
        )
    for n in gone:
        conn.execute("DELETE FROM vector_memory WHERE id = ?", (ids[n],))
    conn.commit()
    install.open()


def _same(install):
    """``(turn position, project, hidden)`` of every row with the shared words."""
    return sorted(
        (int(r["ts"] - _T0), r["project"] or "", r["valid_to"] is not None)
        for r in install.vmem()._conn.execute(
            "SELECT json_extract(metadata_json, '$.timestamp') AS ts, valid_to, "
            "json_extract(metadata_json, '$.project') AS project "
            "FROM vector_memory WHERE text = ?",
            (_X,),
        )
    )


_P = ("p1", "p1")
_P3 = ("p1", "p1", "p1")
#: name: (projects, edits, the rows afterwards, turns left out as unclear)
_CASES = {
    "C": (
        ("p1", "p2"),
        {"gone": [0], "old": [1], "hide": [1], "noproject": [1]},
        [(1, "", True)],
        1,
    ),
    "B": (_P, {"gone": [0], "old": [1], "hide": [1]}, [(1, "p1", True)], 1),
    "A": (_P, {"old": [1], "hide": [1]}, [(0, "p1", False), (1, "p1", True)], 0),
    "D": (
        ("p1", "p2"),
        {"old": [1], "hide": [1], "noproject": [1]},
        [(0, "p1", False), (1, "", True)],
        0,
    ),
    "E": (_P, {"old": [0, 1], "hide": [1]}, [(0, "p1", False), (1, "p1", True)], 0),
    "F": (
        _P,
        {"old": [0, 1], "hide": [1], "noproject": [1]},
        [(0, "p1", False), (1, "", True)],
        0,
    ),
    "E-first-hidden": (
        _P,
        {"old": [0, 1], "hide": [0]},
        [(0, "p1", True), (1, "p1", False)],
        0,
    ),
    "F-first-hidden": (
        _P,
        {"old": [0, 1], "hide": [0], "noproject": [0]},
        [(0, "", True), (1, "p1", False)],
        0,
    ),
    "H": (
        _P3,
        {"old": [0, 1], "hide": [1], "gone": [2]},
        [(0, "p1", False), (1, "p1", True)],
        1,
    ),
    "H2": (
        _P3,
        {"old": [1], "hide": [1], "gone": [2]},
        [(0, "p1", False), (1, "p1", True)],
        1,
    ),
    "two-hidden": (
        _P,
        {"old": [0, 1], "hide": [0, 1]},
        [(0, "p1", True), (1, "p1", True)],
        0,
    ),
}


def _command(install, name):
    if name == "reindex":
        return install.reindex(), "reindexed_ok"
    return install.reconcile(repair=True), "checked_ok"


@pytest.mark.parametrize(
    "commands",
    [
        ("reindex", "reindex"),
        ("reconcile", "reconcile"),
        ("reindex", "reconcile"),
        ("reconcile", "reindex"),
    ],
    ids="-".join,
)
@pytest.mark.parametrize("case", _CASES)
def test_shared_words_of_an_old_hidden_row_never_come_back(install, case, commands):
    projects, edits, rows, unclear = _CASES[case]
    _build(install, projects, **edits)
    for name in commands:
        out, ok = _command(install, name)
        assert _same(install) == rows
        assert len(install.found()) == sum(not hidden for *_, hidden in rows)
        assert out["unclear_hidden"] == unclear
        assert out[ok] is (unclear == 0)
        assert out.get("missing", 0) == 0
        assert install.vmem().reindex_needed("a")["unfinished"] is False


#: Visible rows that record no project: name: (projects, edits, rows after a
#: reindex, rows after a reconcile, unclear after each of them)
_UNLABELLED = {
    # The hidden row is of p2, so the turn of p1 is not hidden and is rebuilt.
    "other-project": (
        ("p1", "p2"),
        {"old": [0, 1], "hide": [1], "noproject": [0]},
        [(0, "p1", False), (1, "p2", True)],
        [(0, "", False), (1, "p2", True)],
        (0, 0),
    ),
    # The same, but the visible row belongs to a turn without a project.
    "no-project-at-all": (
        (None, "p2"),
        {"old": [0, 1], "hide": [1]},
        [(0, "", False), (1, "p2", True)],
        [(0, "", False), (1, "p2", True)],
        (0, 0),
    ),
    # The hidden row has no turn and is of p2, so neither turn is hidden.
    "hidden-without-a-turn": (
        ("p1", "p3"),
        {"old": [0], "noproject": [0], "gone": [1], "hidden_directly": "p2"},
        [(0, "p1", False), (1, "p3", False), (9, "p2", True)],
        [(0, "", False), (9, "p2", True)],
        (0, 1),
    ),
    # Twice in one project: the row gets the project, not an archive id.
    "same-project": (
        _P,
        {"old": [0, 1], "hide": [1], "noproject": [0]},
        [(0, "p1", False), (1, "p1", True)],
        [(0, "", False), (1, "p1", True)],
        (0, 0),
    ),
    "same-project-hidden-too": (
        _P,
        {"old": [0, 1], "hide": [1], "noproject": [0, 1]},
        [(0, "p1", False), (1, "", True)],
        [(0, "", False), (1, "", True)],
        (0, 0),
    ),
    # Twice in p1 and once in p2, whose turn is certainly not hidden and is
    # built again. The row may be of either, so it gets no project by guessing.
    "same-project-and-another": (
        ("p1", "p1", "p2"),
        {"old": [0, 1], "hide": [1], "noproject": [0], "gone": [2]},
        [(1, "p1", True), (2, "p2", False)],
        [(0, "", False), (1, "p1", True)],
        (1, 1),
    ),
    # The same rows, but this time it was the other project's.
    "another-and-same-project": (
        ("p1", "p2", "p2"),
        {"old": [0, 1], "hide": [1], "noproject": [0], "gone": [2]},
        [(0, "p1", False), (1, "p2", True)],
        [(0, "", False), (1, "p2", True)],
        (1, 1),
    ),
    # The row of p2 has no archive id and nothing hidden: one row afterwards.
    "same-project-and-an-old-row-of-another": (
        ("p1", "p1", "p2"),
        {"old": [0, 1, 2], "hide": [1], "noproject": [0]},
        [(0, "p1", False), (1, "p1", True), (2, "p2", False)],
        [(0, "", False), (1, "p1", True), (2, "p2", False)],
        (0, 0),
    ),
    # The row may be of p1 or of p2, and both have a hidden twin: it goes.
    "two-hidden-projects": (
        ("p1", "p1", "p2", "p2"),
        {"old": [0, 1, 2], "hide": [1, 2], "noproject": [0], "gone": [3]},
        [(1, "p1", True), (2, "p2", True)],
        [(0, "", False), (1, "p1", True), (2, "p2", True)],
        (2, 1),
    ),
    # Neither row says whose it is, so no turn is certain: the row stays.
    "two-projects-hidden-too": (
        ("p1", "p2"),
        {"old": [0, 1], "hide": [1], "noproject": [0, 1]},
        [(0, "", False), (1, "", True)],
        [(0, "", False), (1, "", True)],
        (0, 0),
    ),
    # The archive id says which turn it is, so its project is known.
    "known-archive-id": (
        _P,
        {"old": [1], "hide": [1], "noproject": [0]},
        [(0, "p1", False), (1, "p1", True)],
        [(0, "", False), (1, "p1", True)],
        (0, 0),
    ),
}


@pytest.mark.parametrize("command", ["reindex", "reconcile"])
@pytest.mark.parametrize("case", _UNLABELLED)
def test_a_visible_row_without_a_project_gets_it_back(install, case, command):
    projects, edits, reindexed, reconciled, unclear = _UNLABELLED[case]
    _build(install, projects, **edits)
    rows = reindexed if command == "reindex" else reconciled
    for _ in range(2):  # and again, it changes nothing
        out, ok = _command(install, command)
        assert _same(install) == rows
        assert out["unclear_hidden"] == unclear[command == "reconcile"]
        assert out[ok] is (out["unclear_hidden"] == 0)
        assert len(install.found()) == sum(not hidden for *_, hidden in rows)
    # Whatever ran before, a reindex ends in the same place.
    install.reindex()
    assert _same(install) == reindexed


@pytest.mark.parametrize("case", _UNLABELLED)
def test_a_dry_run_tells_what_the_reindex_will_leave_out(install, case):
    projects, edits, _, _, unclear = _UNLABELLED[case]
    _build(install, projects, **edits)
    before = _same(install)
    out = run(api.reindex(agent="a", data_dir=install.data, check=True))
    assert out["unclear_hidden"] == unclear[0]
    assert _same(install) == before


@pytest.mark.parametrize("projects", [(), ("p1",)], ids=str)
def test_a_visible_row_that_never_had_a_turn_stays(install, projects):
    """Nothing in the archive could bring it back, and the hidden row records no
    project, so nothing says it need not stay."""
    _build(install, projects)
    vmem = install.vmem()
    for n in (7, 8):
        run(vmem.add(_X, {"agent": "a", "timestamp": _T0 + n}))
    newest = vmem._conn.execute("SELECT max(id) FROM vector_memory").fetchone()[0]
    vmem._conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (newest,))
    vmem._conn.commit()
    before = _same(install)
    assert [ts for ts, *_ in before] == [*range(len(projects)), 7, 8]
    for _ in range(2):
        out = install.reindex()
        assert _same(install) == before
        assert (out["unclear_hidden"], out["reindexed_ok"]) == (0, True)


def test_one_turn_does_not_give_its_project_to_two_rows(install):
    """Two visible rows, but only one turn is left that they can belong to."""
    _build(install, _P, old=[0, 1], hide=[1], noproject=[0])
    run(install.vmem().add(_X, {"agent": "a", "timestamp": _T0 + 7}))
    for _ in range(2):
        out = install.reindex()
        assert _same(install) == [(0, "p1", False), (1, "p1", True)]
        assert (out["unclear_hidden"], out["reindexed_ok"]) == (0, True)


def test_a_project_does_not_see_the_rebuilt_row_of_another(install):
    edits = _UNLABELLED["other-project"][1]
    _build(install, ("p1", "p2"), **edits)

    def _seen(project):
        return [
            h
            for h in run(
                api.search(_X, agent="a", project=project, data_dir=install.data)
            )
            if h.get("source") != "archive"
        ]

    assert _seen("p2")  # the row without a project is seen everywhere
    install.reindex()
    assert _seen("p1") and not _seen("p2")


def test_a_reindex_cut_short_after_the_clear_still_gives_the_project_back(
    install, monkeypatch
):
    projects, edits, rows, *_ = _UNLABELLED["other-project"]
    _build(install, projects, **edits)

    async def _crash(vmem, text, meta, *args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _crash)
        with pytest.raises(KeyboardInterrupt):
            install.reindex()
    install.open()
    out = install.reindex()
    assert _same(install) == rows
    assert (out["unclear_hidden"], out["reindexed_ok"]) == (0, True)


def test_the_hidden_row_itself_does_not_change(install):
    """Nothing in it says which turn it was, so nothing is written into it."""
    _build(install, _P, old=[1], hide=[1])
    select = (
        "SELECT id, text, valid_to, metadata_json FROM vector_memory "
        "WHERE valid_to IS NOT NULL"
    )
    before = [tuple(r) for r in install.vmem()._conn.execute(select)]
    audit = run(api.list_hidden_vectors(data_dir=install.data))
    install.reindex()
    assert [tuple(r) for r in install.vmem()._conn.execute(select)] == before
    assert run(api.list_hidden_vectors(data_dir=install.data)) == audit


@pytest.mark.parametrize(
    "turns, rows, unclear",
    [
        (2, [(0, "p1", False), (1, "p1", True)], 0),  # A
        (3, [(0, "p1", False), (1, "p1", True)], 1),  # H2
    ],
    ids=["A", "H2"],
)
def test_a_cut_short_reindex_gives_the_same_answer_again(
    install, monkeypatch, turns, rows, unclear
):
    _build(
        install,
        ("p1",) * turns,
        old=[1],
        hide=[1],
        gone=[2] if turns == 3 else [],
    )
    # Something left to add after the clear, so that the cut happens.
    install.ingest("another turn", project="p1")

    async def _crash(vmem, text, meta, *args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _crash)
        with pytest.raises(KeyboardInterrupt):
            install.reindex()
    install.open()
    assert install.vmem().reindex_needed("a")["unfinished"] is True
    assert _same(install) == rows

    for _ in range(3):
        out = install.reindex()
        assert _same(install) == rows
        assert out["unclear_hidden"] == unclear
        assert out["reindexed_ok"] is (unclear == 0)
        assert install.vmem().reindex_needed("a")["unfinished"] is False


def test_restoring_the_hidden_row_brings_both_turns_back(install):
    _build(install, ("p1", "p2"), gone=[0], old=[1], hide=[1], noproject=[1])
    install.reindex()
    assert _same(install) == [(1, "", True)]
    listed = run(api.list_hidden_vectors(data_dir=install.data))
    run(api.restore_vectors([r["id"] for r in listed], data_dir=install.data))
    out = install.reindex()
    assert _same(install) == [(0, "p1", False), (1, "p2", False)]
    assert (out["unclear_hidden"], out["reindexed_ok"]) == (0, True)


def test_another_agent_with_the_same_words_is_not_touched(install):
    install.ingest(_X, agent="b", project="p1", timestamp=_T0 + 7)
    conn = install.vmem()._conn
    select = "SELECT * FROM vector_memory WHERE json_extract(metadata_json, '$.agent') = 'b'"
    before = [tuple(r) for r in conn.execute(select)]
    install.ingest(_X, project="p2", timestamp=_T0 + 1)
    conn.execute(
        "UPDATE vector_memory SET valid_to = 1, metadata_json = "
        "json_remove(metadata_json, '$.archive_span_id', '$.project') "
        "WHERE json_extract(metadata_json, '$.agent') = 'a'"
    )
    conn.commit()
    install.open()
    install.reindex()
    install.reconcile(repair=True)
    assert [tuple(r) for r in install.vmem()._conn.execute(select)] == before


def test_a_turn_of_a_project_with_nothing_hidden_is_still_added(install):
    _build(install, ("p1", "p2"), gone=[0], old=[1], hide=[1])
    assert install.reconcile(repair=True)["readded"] == 1
    assert _same(install) == [(0, "p1", False), (1, "p2", True)]


def test_a_store_without_hidden_rows_is_rebuilt_as_before(install):
    _build(install, ("p1", "p1", "p2"), gone=[2], old=[0, 1])
    install.reindex()
    assert _same(install) == [(0, "p1", False), (1, "p1", False), (2, "p2", False)]


def _stats(install, scope=None):
    return run(api.dashboard_stats(scope=scope, data_dir=install.data))["vectors"]


def test_the_number_is_kept_shown_and_cleared(install):
    _build(install, ("p1", "p2"), gone=[0], old=[1], hide=[1], noproject=[1])
    assert _stats(install)["unclear_hidden"] == 0
    assert _stats(install)["message"] == ""

    # Dry runs report it and write nothing.
    before = _state(install.path)
    check = run(api.reindex(agent="a", data_dir=install.data, check=True))
    assert (check["unclear_hidden"], check["reindexed_ok"]) == (1, False)
    out = install.reconcile()
    assert (out["unclear_hidden"], out["missing"], out["checked_ok"]) == (1, 0, False)
    assert _state(install.path) == before

    install.reconcile(repair=True)
    install.open()  # after a restart
    assert process_vector_state() == "hidden_unclear"
    block = _stats(install)
    assert (block["state"], block["unclear_hidden"], block["agents"]) == (
        "hidden_unclear",
        1,
        {"a": 1},
    )
    assert "taosmd supersede --list-hidden" in block["message"]
    assert _stats(install, "a")["unclear_hidden"] == 1
    other = _stats(install, "b")
    assert (other["unclear_hidden"], other["agents"], other["message"]) == (0, {}, "")

    listed = run(api.list_hidden_vectors(data_dir=install.data))
    run(api.restore_vectors([r["id"] for r in listed], data_dir=install.data))
    stored = _stats(install)["unclear_hidden"]
    assert install.reconcile()["unclear_hidden"] == 0
    assert _stats(install)["unclear_hidden"] == stored == 1  # a dry run keeps it
    install.reindex()
    assert _stats(install)["unclear_hidden"] == 0
    assert process_vector_state() != "hidden_unclear"


def test_the_number_does_not_hide_that_the_fallback_filled_the_store(install):
    _build(install, ("p1", "p2"), gone=[0], old=[1], hide=[1], noproject=[1])
    conn = install.vmem()._conn
    conn.execute("UPDATE store_meta SET value = ? WHERE key = 'mode'", (_MINILM,))
    conn.commit()
    install.open()
    assert process_vector_state() == "reindex_needed"
    assert install.reconcile(repair=True)["unclear_hidden"] == 1
    assert process_vector_state() == "reindex_needed"
    install.vmem().set_unclear_hidden("a", 0)
    assert process_vector_state() == "reindex_needed"


@pytest.mark.parametrize("command", ["reindex", "reconcile"])
def test_the_command_line_says_what_was_left_out(install, capsys, command):
    _build(install, ("p1", "p2"), gone=[0], old=[1], hide=[1], noproject=[1])
    for extra in (["--check"], []):
        assert cli.main(["--data-dir", install.data, command, "--agent", "a", *extra]) == 0
        printed = capsys.readouterr().out
        assert "UNCLEAR" in printed
        assert "MISSING" not in printed and "MISMATCH" not in printed
        assert "without --check to repair" not in printed
        assert (
            "1 turn(s) have the same words as a memory hidden by an early version and "
            "were left out of vector search. They are still in the archive. See "
            "`taosmd supersede --list-hidden`; restore the hidden row, then run "
            "reindex again." in printed
        )
