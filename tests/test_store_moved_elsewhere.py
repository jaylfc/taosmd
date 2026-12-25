"""A second process moves the store, and what a failed vector write leaves behind."""

# ruff: noqa: F811 - `install` is a fixture of test_reindex_repair

from __future__ import annotations

import base64
import json
import sqlite3

import pytest

from taosmd import api, config
from taosmd.collections import CollectionStore, ingest_folder
from taosmd.vector_memory import StoreModeMismatch, VectorMemory, process_vector_state

from .test_embedder_fallback_guard import (
    _BASE,
    _MINILM,
    _f32,
    _install_model,
    _marker,
    _no_onnxruntime,
    _state,
    _working_onnx,
)
from .test_reindex_repair import (  # noqa: F401 - install is a fixture
    _QMD,
    _archive_only,
    _Client,
    _model_arrives,
    _second_process,
    _set_marker,
    install,
    run,
)

_UNNAMED = f"{_BASE};dense_format=f32"


def _fallback_process(install, http=None, degrade=True):
    """Another process that runs on the fallback embedder."""
    vm = VectorMemory(
        db_path=str(install.path / "vector-memory.db"),
        embed_mode="qmd",
        requested_embed_mode="onnx",
        data_dir=install.data,
        degrade_on_mismatch=degrade,
    )
    run(vm.init(http_client=http or _Client(768)))
    return vm


def _onnx_process(install, name):
    """Another process with the model ``name`` (384 long, as both small ones are)."""
    path = install.path / "models" / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.onnx").write_bytes(b"stand-in model")
    vm = VectorMemory(
        db_path=str(install.path / "vector-memory.db"),
        embed_mode="onnx",
        onnx_path=str(path),
        data_dir=install.data,
        degrade_on_mismatch=True,
    )
    run(vm.init())
    return vm


def _raw(install):
    return [
        (r["text"], json.loads(r["metadata_json"]).get("agent"), len(base64.b64decode(r["embedding"])) // 4)
        for r in install.vmem()._conn.execute("SELECT * FROM vector_memory ORDER BY id")
    ]


def _archive_rows(install, agent="a"):
    archive = run(api._ensure_stores(install.data))["archive"]
    return archive._conn.execute(
        "SELECT COUNT(*) FROM archive_index WHERE event_type = 'conversation' AND agent_name = ?",
        (agent,),
    ).fetchone()[0]


def _batch(install, *items):
    return run(
        api.ingest_batch([{"id": i, "text": t} for i, t in items], agent="a", data_dir=install.data)
    )


def _assert_stale(install, stale, caplog, agent="a"):
    """Every write is refused, search still answers, and it says so once."""
    before = _raw(install)
    caplog.clear()
    for n in range(3):
        assert run(api._add_vector(stale, f"stale write {n}", {"agent": agent, "archive_span_id": 900 + n})) == -1
    assert _raw(install) == before
    run(stale.search("one"))
    assert stale.vector_state == "off"
    said = [r for r in caplog.records if "another process" in r.getMessage()]
    assert len(said) == 1 and "estart" in said[0].getMessage()
    with pytest.raises(StoreModeMismatch, match="another process"):
        run(stale.begin_reindex(agent))
    assert _raw(install) == before


# -- N1: a process that still runs the old embedder ----------------------------


@pytest.mark.parametrize("marker", [_QMD, _MINILM])
def test_every_write_of_a_stale_process_is_refused(install, monkeypatch, caplog, marker):
    install.ingest("b one", agent="b")
    install.ingest("b two", agent="b")
    install.ingest("a one")
    _set_marker(install, marker)
    stale = _fallback_process(install)
    _model_arrives(install, monkeypatch)
    install.reindex("a")
    _assert_stale(install, stale, caplog)
    run(stale.close())


def test_a_stale_process_with_a_model_of_the_same_length_is_refused(install, monkeypatch, caplog):
    _working_onnx(monkeypatch)
    _install_model(install.path)
    stale = _onnx_process(install, "arctic-embed-s")
    run(stale.add("a one", {"agent": "a"}))
    new = _onnx_process(install, "minilm-onnx")
    assert new.finish_reindex("a", 0, run(new.begin_reindex("a"))[2])
    run(new.close())
    _assert_stale(install, stale, caplog)
    run(stale.close())


def test_a_stale_process_that_only_searches_notices_too(install, monkeypatch):
    install.ingest("a one long enough")
    stale = _fallback_process(install)
    _model_arrives(install, monkeypatch)
    install.reindex("a")
    run(stale.search("a one"))
    assert stale.vectors_disabled is True
    run(stale.close())


def test_a_stale_process_is_refused_while_the_rebuild_runs(install, monkeypatch):
    for n in range(40):
        install.ingest(f"b turn {n}", agent="b")
    install.ingest("a one")
    stale = _fallback_process(install)
    _model_arrives(install, monkeypatch)
    late = _archive_only(install, "late a")
    real, got = api._add_vector, []

    async def _add(vmem, text, meta, *args):
        if not got:
            got.append(await real(stale, "late a", late))
        return await real(vmem, text, meta, *args)

    monkeypatch.setattr(api, "_add_vector", _add)
    install.reindex("a")
    assert got == [-1]
    assert {n for _, agent, n in _raw(install) if agent == "a"} == {384}
    run(stale.close())


def test_without_degrade_every_write_and_search_raises(install, monkeypatch):
    install.ingest("a one")
    stale = _fallback_process(install, degrade=False)
    _model_arrives(install, monkeypatch)
    install.reindex("a")
    for _ in range(3):
        with pytest.raises(StoreModeMismatch, match="another process"):
            run(stale.add("late", {"agent": "a"}))
    with pytest.raises(StoreModeMismatch, match="another process"):
        run(stale.search("one"))
    run(stale.close())


def test_an_empty_store_taken_over_takes_more_than_one_write(install, monkeypatch):
    install.vmem()
    _set_marker(install, _QMD)
    _model_arrives(install, monkeypatch)
    for n in range(3):
        assert install.ingest(f"turn {n}").get("vector_failures", 0) == 0
    assert _marker(install.vmem()) == _MINILM
    assert len(install.rows()) == 3


def test_the_first_fallback_store_takes_writes_between_other_commits(install):
    install.vmem()
    _set_marker(install, _MINILM)
    install.open()
    other = _fallback_process(install)
    for n in range(3):
        assert install.ingest(f"turn {n}").get("vector_failures", 0) == 0
        assert run(other.add(f"other {n}", {"agent": "b"})) > 0
    assert _marker(install.vmem()) == _QMD
    run(other.close())


# -- N2: reconcile adds the turn that is missing, and counts what it added -----


def test_reconcile_restores_a_repeated_text(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest("yes please do")
    install.reindex("a")
    late = _archive_only(install, "yes please do")
    out = install.reconcile("a", repair=True)
    assert (out["missing"], out["readded"]) == (1, 1)
    assert late["archive_span_id"] in install.vmem().archived_rows("a")
    assert install.reconcile("a")["missing"] == 0


def test_reconcile_finishes_a_cut_short_reindex_with_repeated_texts(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    for text in ("same", "one", "same", "two", "same"):
        install.ingest(text)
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
    out = install.reconcile("a", repair=True)
    assert (out["missing"], out["readded"], out["unfinished"]) == (3, 3, False)
    assert len(_raw(install)) == 5
    assert len(install.vmem().archived_rows("a")) == 5


def test_reconcile_does_not_count_a_turn_that_was_not_inserted(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest("one")
    install.reindex("a")
    conn = install.vmem()._conn
    conn.execute(
        "INSERT OR REPLACE INTO store_meta VALUES ('reindex:a', ?)", (json.dumps({"pending": True}),)
    )
    conn.commit()
    meta = _archive_only(install, "two")
    other = _second_process(install)
    vmem = install.vmem()
    embed = vmem._embed_row

    async def _another_process_is_faster(text):
        await other.add(text, meta)
        return await embed(text)

    monkeypatch.setattr(vmem, "_embed_row", _another_process_is_faster)
    out = install.reconcile("a", repair=True)
    run(other.close())
    assert (out["missing"], out["readded"], out["unfinished"]) == (1, 0, True)
    assert len(_raw(install)) == 2


# -- N3: a batch sent again while vectors are off ------------------------------


def test_a_retried_batch_is_archived_once_and_gets_its_vector_later(install, monkeypatch):
    install.ingest("before the model")
    _model_arrives(install, monkeypatch)
    first = _batch(install, ("id-1", "a batch item"), ("id-2", "  "))
    assert (first["ingested"], first["vector_failures"]) == (1, 1)
    archived = _archive_rows(install)
    claims = run(api._ensure_stores(install.data))["claims"]
    counted = claims._conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    for _ in range(2):
        again = _batch(install, ("id-1", "a batch item"), ("id-2", "  "))
        assert (again["ingested"], again["skipped"]) == (0, 2)
        assert (again["vector_failures"], again["degraded"]) == (1, True)
    assert _archive_rows(install) == archived
    assert claims._conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0] == counted
    install.reindex("a")
    assert sorted(install.rows()) == ["a batch item", "before the model"]
    assert _batch(install, ("id-1", "a batch item"))["skipped"] == 1


def test_a_retried_batch_is_embedded_once_vectors_work_again(install):
    http = _Client(0)
    install.vmem()._http = http
    assert _batch(install, ("id-1", "a batch item"))["vector_failures"] == 1
    http.dim = 768
    out = _batch(install, ("id-1", "a batch item"))
    assert (out["ingested"], out["skipped"], "degraded" in out) == (1, 0, False)
    assert _archive_rows(install) == 1
    assert len(install.vmem().archived_rows("a")) == 1
    assert install.reconcile("a")["missing"] == 0


def _claim_spans(install):
    claims = run(api._ensure_stores(install.data))["claims"]
    return [
        json.loads(r["archive_span_ids"])
        for r in claims._conn.execute("SELECT archive_span_ids FROM claims")
    ]


@pytest.mark.parametrize("failing", ["vector", "claims"])
def test_a_batch_stopped_halfway_gets_its_claims_when_sent_again(install, monkeypatch, failing):
    stores = run(api._ensure_stores(install.data))

    async def _locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    store, method = (stores["vector"], "add") if failing == "vector" else (stores["claims"], "add_claim_ex")
    item = ("id-1", "Alice uses Python.")
    with monkeypatch.context() as m:
        m.setattr(store, method, _locked)
        if failing == "claims":  # the batch is not stopped; the turn has no claims yet
            out = _batch(install, item)
            assert (out["ingested"], out["claim_failures"]) == (1, 1)
            assert _archive_rows(install) == 1
            assert len(install.vmem().archived_rows("a")) == 1
            assert _claim_spans(install) == []
        else:
            with pytest.raises(sqlite3.OperationalError):
                _batch(install, item)
    if failing == "claims":  # they come back with the next claims write that works
        (span,) = install.vmem().archived_rows("a")
        assert _batch(install, ("id-2", "Bob uses Rust."))["ingested"] == 1
        assert [span] in _claim_spans(install)
        return
    assert _batch(install, item)["ingested"] == 1
    assert _archive_rows(install) == 1
    (span,) = install.vmem().archived_rows("a")
    spans = _claim_spans(install)
    assert spans and all(s == [span] for s in spans)


@pytest.mark.parametrize("change", ["text", "project"])
def test_the_same_id_with_other_content_is_archived_too(install, change):
    http = _Client(0)
    install.vmem()._http = http

    def _send(text, project):
        return run(api.ingest_batch(
            [{"id": "id-1", "text": text}], agent="a", project=project, data_dir=install.data
        ))

    first = ("the first text", "p1")
    second = ("another text", "p1") if change == "text" else ("the first text", "p2")
    assert _send(*first)["vector_failures"] == 1
    for _ in range(2):  # archived once, however often it is sent
        assert _send(*second)["vector_failures"] == 1
        assert _archive_rows(install) == 2
    http.dim = 768
    assert _send(*second)["ingested"] == 1
    assert _archive_rows(install) == 2
    (row,) = install.vmem()._conn.execute("SELECT text, metadata_json FROM vector_memory")
    assert (row["text"], json.loads(row["metadata_json"])["project"]) == second
    # The first text is still a turn without a vector, which reconcile repairs.
    assert install.reconcile("a", repair=True)["readded"] == 1


def test_an_item_with_another_secret_is_archived_too(install):
    http = _Client(0)
    install.vmem()._http = http
    for n, secret in enumerate(("one", "two"), 1):
        out = _batch(install, ("id-1", f"note <private>{secret}</private>"))
        assert (out["ingested"], out["vector_failures"]) == (1, 1)
        assert _archive_rows(install) == n
    archive = run(api._ensure_stores(install.data))["archive"]
    texts = {
        json.loads(r["data_json"])["content"]
        for r in archive._conn.execute("SELECT data_json FROM archive_index")
    }
    assert texts == {"note [REDACTED:private]"}  # the archive cannot tell them apart


# -- N4: the state says off when nothing can be written or found ---------------


def test_the_state_follows_an_embedder_that_does_not_answer(install):
    http = _Client(0)
    vmem = install.vmem()
    assert process_vector_state() == "unknown"  # nothing asked yet
    vmem._http = http
    install.ingest("one")
    assert process_vector_state() == "off"
    http.dim = 768
    install.ingest("two")
    assert process_vector_state() == "on"
    http.dim = 0
    run(vmem.search("one"))
    assert process_vector_state() == "off"
    http.dim = 768
    run(vmem.search("one"))
    assert process_vector_state() == "on"


def test_an_empty_query_does_not_turn_the_state_off(install):
    install.ingest("one")
    install.vmem()._http = _Client(0)
    run(install.vmem().search(" "))
    assert process_vector_state() == "on"


def test_a_refused_write_shows_until_a_write_succeeds(install):
    install.ingest("one")
    http = _Client(512)
    install.vmem()._http = http
    assert install.ingest("two")["vector_failures"] == 1
    assert process_vector_state() == "off"
    http.dim = 768
    run(install.vmem().search("one"))
    assert process_vector_state() == "off"
    install.ingest("three")
    assert process_vector_state() == "on"


def test_reconcile_cannot_turn_vectors_on_while_they_are_off(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest("one")
    conn = install.vmem()._conn
    conn.execute(
        "INSERT INTO store_meta VALUES ('reindex:a', ?)", (json.dumps({"pending": True}),)
    )
    conn.commit()
    _no_onnxruntime(monkeypatch)
    install.open()
    assert process_vector_state() == "off"
    install.reconcile("a", repair=True)
    assert process_vector_state() == "off"


# -- N5: a changed document whose new text cannot be stored --------------------


@pytest.fixture
def docs(install):
    source = install.path / "src"
    source.mkdir()
    (source / "one.md").write_text("The old text of the document.")
    (source / "gone.md").write_text("A document that will be deleted.")
    config.set_collections_allowed_roots([str(source)], data_dir=install.data)
    registry = CollectionStore(install.data)
    col = registry.create(name="docs", kind="docs", source_path=str(source))["id"]
    yield source, registry, col
    registry.close()


def _index(install, col):
    return run(ingest_folder(col, data_dir=install.data))


def _visible(install):
    return sorted(
        r["text"]
        for r in install.vmem()._conn.execute("SELECT text FROM vector_memory WHERE valid_to IS NULL")
    )


def test_a_changed_document_stays_until_its_new_text_is_stored(install, docs):
    source, registry, col = docs
    _index(install, col)
    assert registry.get(col)["status"] == "ready"
    indexed_at = registry.get(col)["last_indexed"]
    http = _Client(0)
    install.vmem()._http = http
    (source / "one.md").write_text("The new text of the document.")
    (source / "gone.md").unlink()

    archived = None
    for _ in range(2):
        stats = _index(install, col)
        assert (stats["files_failed"], stats["files_indexed"], stats["degraded"]) == (1, 0, True)
        row = registry.get(col)
        assert row["status"] == "error" and "1 file" in row["error"]
        assert row["last_indexed"] == indexed_at
        assert _visible(install) == ["The old text of the document."]
        assert archived in (None, _archive_rows(install, col))
        archived = _archive_rows(install, col)

    http.dim = 768
    stats = _index(install, col)
    assert (stats["files_indexed"], stats["files_failed"], stats["chunks_superseded"]) == (1, 0, 1)
    assert registry.get(col)["status"] == "ready"
    assert _visible(install) == ["The new text of the document."]
    assert _archive_rows(install, col) == archived


def test_a_document_put_back_after_a_failed_change_is_kept(install, docs):
    source, registry, col = docs
    _index(install, col)
    http = _Client(0)
    install.vmem()._http = http
    (source / "one.md").write_text("The new text of the document.")
    _index(install, col)
    http.dim = 768
    (source / "one.md").write_text("The old text of the document.")
    _index(install, col)
    assert registry.get(col)["status"] == "ready"
    assert _visible(install) == ["A document that will be deleted.", "The old text of the document."]


def test_a_document_changed_back_and_forth_is_found_each_time(install, docs):
    source, _, col = docs
    (source / "gone.md").unlink()
    for text in ("Text A.", "Text B.", "Text A.", "Text B."):
        (source / "one.md").write_text(text)
        _index(install, col)
        assert _visible(install) == [text]


# -- F1, F2: another process writes while the hidden rows are embedded ---------


def test_a_row_of_another_agent_stored_meanwhile_stops_the_reindex(install, monkeypatch):
    _working_onnx(monkeypatch)
    old = _onnx_process(install, "arctic-embed-s")
    run(old.add("a one", {"agent": "a"}))
    run(old.supersede(run(old.add("a hidden", {"agent": "a"}))))
    new = _onnx_process(install, "minilm-onnx")
    real = new._embed_row

    async def _embed(text):
        if text == "a hidden":
            await old.add("b meanwhile", {"agent": "b"})
        return await real(text)

    monkeypatch.setattr(new, "_embed_row", _embed)
    with pytest.raises(StoreModeMismatch, match="other agents"):
        run(new.begin_reindex("a"))
    assert _marker(new).endswith("arctic-embed-s")
    assert new._conn.execute("SELECT COUNT(*) FROM vector_memory").fetchone()[0] == 3
    run(old.close())
    run(new.close())


def test_cleared_counts_the_rows_that_were_deleted(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest("one")
    other = _onnx_process(install, "minilm-onnx")
    vmem = install.vmem()
    real = vmem.begin_reindex

    async def _begin(agent, turns):
        await other.add("added meanwhile", {"agent": "a"})
        return await real(agent, turns)

    monkeypatch.setattr(vmem, "begin_reindex", _begin)
    assert install.reindex("a")["cleared"] == 2
    run(other.close())


# -- F3: rows, and a marker that does not say which embedder wrote them --------


@pytest.mark.parametrize("marker", [_UNNAMED, None])
def test_an_unnamed_store_of_another_length_is_off_and_can_be_repaired(
    install, monkeypatch, caplog, marker
):
    install.ingest("one from a", agent="a")
    install.ingest("one from b", agent="b")
    _set_marker(install, marker or "")
    if marker is None:  # as old as that, a store holds JSON vectors
        conn = install.vmem()._conn
        conn.execute("DELETE FROM store_meta")
        conn.execute("UPDATE vector_memory SET embedding = ?", (json.dumps([0.25] * 768),))
        conn.commit()
    caplog.clear()
    vmem = _model_arrives(install, monkeypatch)
    assert vmem.vectors_disabled is True
    assert process_vector_state() == "off"
    assert "taosmd reindex" in caplog.text
    before = _state(install.path)
    assert install.ingest("archived meanwhile")["vector_failures"] == 1
    assert _state(install.path) == before
    assert install.reindex("a")["reindexed_ok"] is True
    assert process_vector_state() == "reindex_needed"
    install.open()  # the marker is set by now, and b is still named
    assert _marker(install.vmem()).endswith("embedder=minilm-onnx")
    assert process_vector_state() == "reindex_needed"
    assert install.reindex("b")["reindexed_ok"] is True
    assert process_vector_state() == "on"
    assert _marker(install.vmem()).endswith("embedder=minilm-onnx")
    assert sorted(install.vmem()._length_counts()) == [("a", 384, 2), ("b", 384, 1)]


def test_an_unnamed_store_with_some_rows_of_the_model_is_named(install, monkeypatch):
    for n in range(40):
        install.ingest(f"b {n}", agent="b")
    install.ingest("a one", agent="a")
    conn = install.vmem()._conn
    conn.execute(
        "UPDATE vector_memory SET embedding = ? WHERE text = 'a one'", (_f32(384),)
    )
    conn.commit()
    _set_marker(install, _UNNAMED)
    vmem = _model_arrives(install, monkeypatch)
    assert vmem.vectors_disabled is False
    assert _marker(vmem) == _MINILM
    assert process_vector_state() == "reindex_needed"
    assert install.ingest("a two").get("vector_failures", 0) == 0


# -- R1: an empty store that another process fills while this one opens --------


@pytest.mark.parametrize("marked_first", [True, False])
def test_an_empty_store_is_not_marked_over_a_row_that_just_arrived(
    install, monkeypatch, marked_first
):
    _working_onnx(monkeypatch)
    run(_onnx_process(install, "minilm-onnx").close())
    arctic = f"{_UNNAMED};embedder=arctic-embed-s"
    other = sqlite3.connect(install.path / "vector-memory.db")
    other.execute("DELETE FROM store_meta WHERE key = 'mode'")
    if marked_first:
        other.execute("INSERT INTO store_meta VALUES ('mode', ?)", (arctic,))
    other.commit()
    real, stored = VectorMemory._has_rows, []

    def _has_rows(self):
        found = real(self)
        if not stored:  # the other process stores its row right after this check
            stored.append(found)
            other.execute("INSERT OR REPLACE INTO store_meta VALUES ('mode', ?)", (arctic,))
            other.execute(
                "INSERT INTO vector_memory (text, embedding, metadata_json, created_at) "
                "VALUES ('from the other process', ?, ?, 1.0)",
                (_f32(384), json.dumps({"agent": "a"})),
            )
            other.commit()
        return found

    monkeypatch.setattr(VectorMemory, "_has_rows", _has_rows)
    late = _onnx_process(install, "minilm-onnx")
    other.close()
    assert stored == [False]
    assert _marker(late) == arctic
    assert late.vector_state == "off"
    assert run(late.add("mixed in", {"agent": "a"})) == -1
    assert late._conn.execute("SELECT COUNT(*) FROM vector_memory").fetchone()[0] == 1
    run(late.close())
