"""A turn whose claims could not be written stays stored, is counted and is remembered."""

# ruff: noqa: F811 - `install` is a fixture of test_reindex_repair

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3

import pytest

from taosmd import api, cli, config, store_probe, sync_merge, vector_memory
from taosmd.claims.store import ClaimStore
from taosmd.collections import CollectionStore, ingest_folder
from taosmd.vector_memory import StoreModeMismatch, VectorMemory

from .test_embedder_fallback_guard import _BASE
from .test_reindex_repair import (  # noqa: F401 - install is a fixture
    _Client,
    _model_arrives,
    install,
    run,
)

_FACT = "Alice uses Python."
_TWO_FACTS = "Alice uses Python. Bob uses Rust."
_NO_FACT = "yes please do"


def _stores(install):
    return run(api._ensure_stores(install.data))


def _batch(install, *texts):
    items = [{"id": f"id-{n}", "text": t} for n, t in enumerate(texts)]
    return run(api.ingest_batch(items, agent="a", data_dir=install.data))


def _break_claims(monkeypatch, install):
    """Every claim write fails; returns the list of attempts."""
    tries = []

    async def _locked(*args, **kwargs):
        tries.append(args)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(_stores(install)["claims"], "add_claim_ex", _locked)
    return tries


def _count(install, store, sql):
    return _stores(install)[store]._conn.execute(sql).fetchone()[0]


def _archived(install):
    return _count(install, "archive", "SELECT COUNT(*) FROM archive_index WHERE agent_name = 'a'")


def _claims(install):
    return _count(install, "claims", "SELECT COUNT(*) FROM claims")


def _pending(install):
    rows = install.vmem()._conn.execute(
        "SELECT key, value FROM store_meta WHERE key LIKE 'claims_pending:%' ORDER BY key"
    )
    return {r["key"]: json.loads(r["value"]) for r in rows}


def _keys_of_archive(install):
    rows = _stores(install)["archive"]._conn.execute("SELECT id FROM archive_index")
    return {f"claims_pending:{r['id']}": {"v": 1, "agent": "a"} for r in rows}


def _coverage(install):
    return [
        (r["span_id"], r["extractor_id"], r["run_id"], r["claims_found"], r["target"])
        for r in _stores(install)["claims"]._conn.execute("SELECT * FROM reextract_log")
    ]


def _warnings(caplog, part):
    return [r for r in caplog.records
            if r.levelno == logging.WARNING and part in r.getMessage()]


# -- the check of the store marker ------------------------------------------------


@pytest.mark.parametrize("degrade", [True, False])
def test_a_marker_that_changes_at_every_check_ends(install, monkeypatch, degrade):
    checks = []

    def _moved(self, *args):
        checks.append(args)
        assert len(checks) <= 20, "the store is checked without end"
        return False

    monkeypatch.setattr(VectorMemory, "_mark_checked", _moved)
    vm = VectorMemory(
        db_path=str(install.path / "vector-memory.db"),
        embed_mode="qmd",
        data_dir=install.data,
        degrade_on_mismatch=degrade,
    )
    message = "another process keeps changing which embedder"
    if not degrade:
        with pytest.raises(StoreModeMismatch, match=message):
            run(vm.init(http_client=_Client(768)))
        assert vm._conn is None
    else:
        run(vm.init(http_client=_Client(768)))
        assert vm.vectors_disabled is True and vm.vector_state == "off"
        assert message in vm._reindex_blocked
        assert run(vm.add("late", {"agent": "a"})) == -1
        run(vm.close())
    assert len(checks) == 20


def test_init_closes_its_connection_on_any_error_of_the_check(install, monkeypatch):
    def _locked(self, *args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(VectorMemory, "_check_store_mode", _locked)
    vm = VectorMemory(
        db_path=str(install.path / "vector-memory.db"), embed_mode="qmd", data_dir=install.data
    )
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        run(vm.init(http_client=_Client(768)))
    assert vm._conn is None


# -- a claims failure never stops a turn or a batch -------------------------------


def test_a_batch_goes_on_when_every_claim_write_fails(install, monkeypatch, caplog):
    tries = _break_claims(monkeypatch, install)
    out = _batch(install, _FACT, "Bob uses Rust.", "Carol uses Go.")
    assert (out["ingested"], out["claim_failures"]) == (3, 3)
    assert "degraded" not in out and "vector_failures" not in out
    assert _archived(install) == 3
    assert len(install.vmem().archived_rows("a")) == 3
    assert _claims(install) == 0
    assert len(tries) == 1  # every further try could wait for the busy timeout
    assert _pending(install) == _keys_of_archive(install)
    assert len(_warnings(caplog, "claims of")) == 1
    # The next call tries again.
    assert _batch(install, _FACT, "Bob uses Rust.", "Carol uses Go.", "Dan uses Java.")[
        "claim_failures"
    ] == 1
    assert len(tries) == 2


def test_ingest_goes_on_when_a_claim_write_fails(install, monkeypatch, caplog):
    healthy = install.ingest(_NO_FACT)
    assert "claim_failures" not in healthy
    tries = _break_claims(monkeypatch, install)
    out = run(api.ingest([_FACT, "Bob uses Rust."], agent="a", data_dir=install.data))
    assert (out["archived"], out["claim_failures"]) == (2, 2)
    assert "degraded" not in out
    assert len(install.vmem().archived_rows("a")) == 3
    assert len(tries) == 1
    assert len(_pending(install)) == 2
    assert len(_warnings(caplog, "claims of")) == 1


def test_a_locked_claims_file_stops_no_turn(install):
    claims = _stores(install)["claims"]
    claims._conn.execute("PRAGMA busy_timeout=20")
    other = sqlite3.connect(install.path / "claims.db")
    other.execute("BEGIN IMMEDIATE")
    try:
        out = _batch(install, _FACT, _NO_FACT)
    finally:
        other.close()
    assert (out["ingested"], out["claim_failures"]) == (2, 2)
    assert not claims._conn.in_transaction
    assert "claim_failures" not in install.ingest("Bob uses Rust.")


def test_a_turn_has_all_its_claims_or_none(install, monkeypatch):
    claims = _stores(install)["claims"]
    real, calls = claims.add_claim_ex, []

    async def _second_fails(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        return await real(*args, **kwargs)

    monkeypatch.setattr(claims, "add_claim_ex", _second_fails)
    assert install.ingest(_TWO_FACTS)["claim_failures"] == 1
    assert len(calls) == 2
    assert _claims(install) == 0
    assert not claims._conn.in_transaction


def test_a_turn_without_facts_is_logged_as_looked_at_once(install):
    http = _Client(0)  # no vector, so the item is looked at again when resent
    install.vmem()._http = http
    for _ in range(3):
        out = _batch(install, _NO_FACT)
        assert out["vector_failures"] == 1 and "claim_failures" not in out
    (span,) = [r[0] for r in _coverage(install)]
    assert _coverage(install) == [(span, "regex@1", "ingest_batch", 0, "claims")]
    assert _pending(install) == {}


def test_a_turn_with_facts_needs_no_coverage_row(install):
    install.ingest(_FACT)
    assert _claims(install) == 1 and _coverage(install) == []
    install.ingest(_NO_FACT)
    assert [r[1:] for r in _coverage(install)] == [("regex@1", "ingest", 0, "claims")]


def test_claims_are_written_before_a_vector_write_that_raises(install, monkeypatch):
    async def _locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(install.vmem(), "add", _locked)
    with pytest.raises(sqlite3.OperationalError):
        install.ingest(_FACT)
    assert (_archived(install), _claims(install)) == (1, 1)


# -- the turn is remembered -------------------------------------------------------


def test_both_writes_failing_still_stores_the_turns(install, monkeypatch, caplog):
    _break_claims(monkeypatch, install)

    vmem = install.vmem()
    real = vmem._write_meta

    def _locked(key, value):
        if key.startswith("claims_pending:"):
            raise sqlite3.OperationalError("database is locked")
        real(key, value)

    monkeypatch.setattr(vmem, "_write_meta", _locked)
    out = _batch(install, _FACT, "Bob uses Rust.")
    assert (out["ingested"], out["claim_failures"]) == (2, 2)
    assert _archived(install) == 2
    assert _pending(install) == {}
    assert not install.vmem()._conn.in_transaction
    assert len(_warnings(caplog, "could not be remembered")) == 1


def test_the_turn_is_remembered_while_vectors_are_off(install, monkeypatch):
    install.ingest("one")
    assert _model_arrives(install, monkeypatch).vectors_disabled is True
    _break_claims(monkeypatch, install)
    out = install.ingest(_FACT)
    assert (out["claim_failures"], out["vector_failures"]) == (1, 1)
    assert len(_pending(install)) == 1


def test_the_turn_is_remembered_while_writes_are_refused(install, monkeypatch):
    vmem = install.vmem()
    install.ingest("one")
    vmem._refuse_moved()
    assert vmem._write_refused is True
    _break_claims(monkeypatch, install)
    assert install.ingest(_FACT)["claim_failures"] == 1
    assert len(_pending(install)) == 1


def test_older_readers_of_store_meta_ignore_the_pending_keys(install, monkeypatch):
    install.ingest("one")
    conn = install.vmem()._conn

    def _read():
        state, reason, detail = store_probe._probe_vector_rows(conn, 1)
        return state, reason, detail["marker"], sync_merge._get_store_mode(conn)

    before = _read()
    _break_claims(monkeypatch, install)
    install.ingest(_FACT)
    assert len(_pending(install)) == 1
    assert _read() == before
    assert before[2].startswith(_BASE)
    vmem = install.open()  # a restart reads store_meta too
    assert vmem.vectors_disabled is False
    assert "vector_failures" not in install.ingest("two")


# -- collections and the command line ---------------------------------------------


@pytest.fixture
def docs(install, monkeypatch):
    source = install.path / "src"
    source.mkdir()
    (source / "one.md").write_text(_FACT)
    monkeypatch.setenv("TAOSMD_DATA_DIR", install.data)
    config.set_collections_allowed_roots([str(source)], data_dir=install.data)
    registry = CollectionStore(install.data)
    col = registry.create(name="docs", kind="docs", source_path=str(source))["id"]
    registry.close()
    return col


def test_a_collection_index_counts_claim_failures(install, monkeypatch, docs):
    _break_claims(monkeypatch, install)
    stats = run(ingest_folder(docs, data_dir=install.data))
    assert (stats["chunks_ingested"], stats["claim_failures"]) == (1, 1)
    assert stats["files_indexed"] == 1 and "degraded" not in stats


def test_the_command_line_shows_claim_failures(install, monkeypatch, docs, capsys):
    _break_claims(monkeypatch, install)
    assert cli.main(["collections", "index", docs]) == 0
    assert "chunks_ingested=1 claim_failures=1 " in capsys.readouterr().out
    assert cli.main(["collections", "list"]) == 0
    assert "chunks=1 claim_failures=1 " in capsys.readouterr().out


# -- one pending key that cannot be written ends the tries ------------------------


def test_after_one_key_that_cannot_be_written_no_other_is_tried(install, monkeypatch, caplog):
    _break_claims(monkeypatch, install)
    vmem = install.vmem()
    real, tries = vmem._write_meta, []

    def _locked(key, value):
        if key.startswith("claims_pending:"):
            tries.append(key)
            raise sqlite3.OperationalError("database is locked")
        real(key, value)

    monkeypatch.setattr(vmem, "_write_meta", _locked)
    out = _batch(install, _FACT, "Bob uses Rust.", "Carol uses Go.")
    assert (out["ingested"], out["claim_failures"]) == (3, 3)
    assert len(tries) == 1
    assert len(_warnings(caplog, "could not be remembered")) == 1


# -- a retry finishes a turn that never got its vector ----------------------------

_TURN = {"role": "user", "content": _FACT, "source_id": "s1"}


def _send(install, turn=_TURN, agent="a", **kwargs):
    return run(api.ingest(dict(turn), agent=agent, data_dir=install.data, **kwargs))


def _send_failing(install, monkeypatch, turn=_TURN, **kwargs):
    """The turn is archived; its claims and its vector write fail."""

    async def _locked(*args, **kw):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        _break_claims(m, install)
        m.setattr(install.vmem(), "add", _locked)
        with pytest.raises(sqlite3.OperationalError):
            _send(install, turn, **kwargs)


def _span(install):
    return _count(install, "archive", "SELECT MIN(id) FROM archive_index")


def _vector_rows(install):
    return [
        (r["id"], r["text"], json.loads(r["metadata_json"]))
        for r in install.vmem()._conn.execute("SELECT * FROM vector_memory ORDER BY id")
    ]


def _claim_spans(install):
    rows = _stores(install)["claims"]._conn.execute("SELECT archive_span_ids FROM claims")
    return [json.loads(r["archive_span_ids"]) for r in rows]


def test_a_retry_after_a_failed_vector_write_makes_claims_and_vector(install, monkeypatch):
    _send_failing(install, monkeypatch)
    out = _send(install)
    assert (out["duplicate"], out["archived"], out["archive_id"]) == (True, 0, _span(install))
    ((row_id, text, meta),) = _vector_rows(install)
    assert out["vector_id"] == row_id
    assert (text, meta["archive_span_id"], meta["source_id"]) == (_FACT, _span(install), "s1")
    assert _claim_spans(install) == [[_span(install)]]
    assert _archived(install) == 1
    assert install.found() == [_FACT] and _pending(install) == {}
    again = _send(install)
    assert again["vector_id"] == row_id and len(_vector_rows(install)) == 1


def test_the_retry_row_is_the_row_a_normal_ingest_writes(install, monkeypatch):
    turn = dict(_TURN, session_id="one", turn_index=3, session_date="2026-01-02", timestamp=5.0)
    _send(install, turn, agent="b", project="p")
    _send_failing(install, monkeypatch, turn, project="p")
    _send(install, turn, project="p")
    (_, _, normal), (_, _, retried) = _vector_rows(install)
    drop = ("agent", "archive_span_id")
    assert {k: v for k, v in retried.items() if k not in drop} == {
        k: v for k, v in normal.items() if k not in drop
    }
    assert retried["agent"] == "a" and retried["project"] == "p"


def test_a_retry_whose_vector_fails_again_counts_it(install, monkeypatch):
    _send_failing(install, monkeypatch)
    install.vmem()._http = _Client(0)
    out = _send(install)
    assert (out["vector_failures"], out["degraded"], out["vector_id"]) == (1, True, None)
    assert len(_claim_spans(install)) == 1


def test_a_retry_with_two_archive_rows_of_one_source_id(install, monkeypatch):
    _send_failing(install, monkeypatch)
    run(_stores(install)["archive"].record("conversation", dict(_TURN), agent_name="a"))
    out = _send(install)
    assert _archived(install) == 2
    ((row_id, _, meta),) = _vector_rows(install)
    assert (out["vector_id"], meta["archive_span_id"]) == (row_id, out["archive_id"])


@pytest.mark.parametrize("off", ["disabled", "refused"])
def test_a_retry_while_vectors_are_off_changes_nothing(install, monkeypatch, off):
    install.ingest(_NO_FACT)
    _send_failing(install, monkeypatch)
    if off == "disabled":
        vmem = _model_arrives(install, monkeypatch)
        assert vmem.vectors_disabled is True
    else:
        vmem = install.vmem()
        vmem._refuse_moved()
    before = (_claims(install), _vector_rows(install), _pending(install))
    extracted = []
    monkeypatch.setattr(
        "taosmd.claims.extract.claims_from_text", lambda *a: extracted.append(a) or []
    )
    out = _send(install)
    assert out["duplicate"] is True and out["vector_id"] is None
    assert "vector_failures" not in out and "claim_failures" not in out
    assert extracted == []
    assert (_claims(install), _vector_rows(install), _pending(install)) == before


def _old_row(install, hidden):
    """A vector row of an early version: the turn's words and no archive id."""
    vmem = install.vmem()
    row_id = run(vmem.add(_FACT, {"agent": "a"}))
    if hidden:
        assert run(vmem.supersede(row_id))


@pytest.mark.parametrize("hidden", [True, False])
def test_a_retry_adds_no_vector_beside_an_old_row_of_the_same_words(install, monkeypatch, hidden):
    _send_failing(install, monkeypatch)
    _old_row(install, hidden)
    out = _send(install)
    assert out["vector_id"] is None and "vector_failures" not in out
    assert len(_vector_rows(install)) == 1
    assert install.found() == ([] if hidden else [_FACT])
    assert _claim_spans(install) == [[_span(install)]]


@pytest.mark.parametrize("hidden", [True, False])
def test_a_batch_sent_again_adds_no_vector_beside_an_old_row(install, monkeypatch, hidden):
    install.vmem()._http = _Client(0)
    assert _batch(install, _FACT)["vector_failures"] == 1
    install.vmem()._http = _Client(768)
    _old_row(install, hidden)
    out = _batch(install, _FACT)
    assert (out["ingested"], out["skipped"]) == (0, 1)
    assert "vector_failures" not in out
    assert install.found() == ([] if hidden else [_FACT])


# -- reconcile and reindex restore claims -----------------------------------------


def _without_claims(install, monkeypatch, *texts):
    """Turns that have no claims and no pending key, as after a killed process."""

    async def _lost(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(_stores(install)["claims"], "add_turn", _lost, raising=False)
        _break_claims(m, install)
        for text in texts:
            install.ingest(text)
    vmem = install.vmem()
    vmem._conn.execute("DELETE FROM store_meta WHERE key LIKE 'claims_pending:%'")
    vmem._conn.commit()


def _no_extraction(monkeypatch):
    def _no(*args):
        raise AssertionError("extracted again")

    monkeypatch.setattr("taosmd.claims.extract.claims_from_text", _no)


def test_reconcile_restores_the_claims_of_a_turn_without_a_key(install, monkeypatch):
    _without_claims(install, monkeypatch, _TWO_FACTS, _NO_FACT)
    out = install.reconcile(repair=True)
    assert (out["claims_unchecked"], out["claims_restored"], out["readded"]) == (2, 2, 0)
    assert "claim_failures" not in out
    assert _claims(install) == 2
    assert [r[1:] for r in _coverage(install)] == [("regex@1", "reconcile", 0, "claims")]
    _no_extraction(monkeypatch)
    again = install.reconcile(repair=True)
    assert (again["claims_unchecked"], again["claims_restored"]) == (0, 0)
    assert _claims(install) == 2


def test_a_supported_claim_stays_supported(install, monkeypatch):
    install.ingest(_FACT)
    claims = _stores(install)["claims"]
    run(claims.set_status(1, "supported", "judge"))
    _without_claims(install, monkeypatch, "alice uses python.")
    out = install.reconcile(repair=True)
    assert out["claims_restored"] == 0  # merged into the row that has the verdict
    got = run(claims.get(1))
    assert got["status"] == "supported" and len(got["archive_span_ids"]) == 2


def test_reconcile_check_reads_only(install, monkeypatch):
    _without_claims(install, monkeypatch, _FACT)
    install.vmem().set_claims_pending(_span(install), "a")

    def _dump():
        return list(_stores(install)["claims"]._conn.iterdump())

    before = (_dump(), _pending(install))
    _no_extraction(monkeypatch)
    out = install.reconcile(repair=False)
    assert (out["claims_unchecked"], out["claims_restored"], out["checked_ok"]) == (1, 0, True)
    assert (_dump(), _pending(install)) == before


def test_reconcile_restores_claims_while_vectors_are_off(install, monkeypatch):
    install.ingest(_NO_FACT)
    _without_claims(install, monkeypatch, _FACT)
    assert _model_arrives(install, monkeypatch).vectors_disabled is True
    out = install.reconcile(repair=True)
    assert (out["claims_restored"], out["readded"]) == (1, 0)


def test_reconcile_gives_a_hidden_turn_its_claims_and_no_vector(install, monkeypatch):
    _send_failing(install, monkeypatch)
    _old_row(install, hidden=True)
    out = install.reconcile(repair=True)
    assert (out["claims_restored"], out["readded"]) == (1, 0)
    assert install.found() == [] and _pending(install) == {}


def test_reconcile_clears_every_key_whose_claims_are_in(install, monkeypatch):
    install.ingest("Bob uses Rust.", agent="b")
    install.ingest("Carol uses Go.")
    with monkeypatch.context() as m:
        _break_claims(m, install)
        install.ingest(_FACT)
    bob, carol = _span(install), _span(install) + 1
    vmem = install.vmem()
    # Keys left behind for turns that have their claims, one of another agent.
    vmem.set_claims_pending(carol, "a")
    vmem.set_claims_pending(bob, "b")
    assert len(_pending(install)) == 3
    install.reconcile(repair=True)
    assert list(_pending(install)) == [f"claims_pending:{bob}"]


def test_reconcile_goes_on_when_claim_writes_fail(install, monkeypatch):
    install.vmem()._http = _Client(0)
    _without_claims(install, monkeypatch, _FACT, "Bob uses Rust.")
    install.vmem()._http = _Client(768)
    tries = _break_claims(monkeypatch, install)
    out = install.reconcile(repair=True)
    assert (out["claim_failures"], out["claims_restored"], out["readded"]) == (2, 0, 2)
    assert len(tries) == 1 and len(_pending(install)) == 2


def test_reconcile_repairs_the_vectors_before_it_makes_claims(install, monkeypatch):
    install.vmem()._http = _Client(0)
    _without_claims(install, monkeypatch, _FACT)
    install.vmem()._http = _Client(768)
    claims = _stores(install)["claims"]
    vmem, real, found = install.vmem(), claims.add_turn, []

    async def _record(*args, **kwargs):
        # A long claims pass must not delay the repair of what was found missing.
        found.append([row["text"] for row in vmem._rows_of("a", "TRUE")])
        return await real(*args, **kwargs)

    monkeypatch.setattr(claims, "add_turn", _record)
    out = install.reconcile(repair=True)
    assert (out["readded"], out["claims_restored"]) == (1, 1)
    assert found == [[_FACT]]


def test_reconcile_says_when_the_claims_store_cannot_be_read(install, monkeypatch, capsys):
    install.ingest(_FACT)

    async def _broken(self, *args):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(ClaimStore, "covered_span_ids", _broken)
    out = install.reconcile(repair=True)
    assert (out["claims_unchecked"], out["claims_restored"]) == (None, 0)
    assert out["checked_ok"] is True
    cli.main(["--data-dir", install.data, "reconcile", "--agent", "a"])
    assert "claims_unchecked=unknown  claims_restored=0" in capsys.readouterr().out


def test_reindex_makes_the_claims_of_the_turns_it_adds(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    install.ingest(_NO_FACT)
    _without_claims(install, monkeypatch, _FACT)
    out = install.reindex()
    assert out["reindexed_ok"] is True and "claim_failures" not in out
    assert _claims(install) == 1
    _no_extraction(monkeypatch)
    install.reindex()
    assert _claims(install) == 1


def test_reindex_counts_claim_failures(install, monkeypatch):
    _model_arrives(install, monkeypatch)
    _without_claims(install, monkeypatch, _FACT)
    _break_claims(monkeypatch, install)
    out = install.reindex()
    assert (out["claim_failures"], out["readded"], out["reindexed_ok"]) == (1, 1, True)
    assert len(_pending(install)) == 1


def test_reconcile_on_the_command_line_prints_both_numbers(install, monkeypatch, capsys):
    _without_claims(install, monkeypatch, _FACT)
    cli.main(["--data-dir", install.data, "reconcile", "--agent", "a", "--check"])
    assert "claims_unchecked=1  claims_restored=0" in capsys.readouterr().out
    cli.main(["--data-dir", install.data, "reconcile", "--agent", "a"])
    assert "claims_unchecked=1  claims_restored=1" in capsys.readouterr().out


# -- missing claims come back by themselves ---------------------------------------


def _stats(install):
    return run(api.dashboard_stats(data_dir=install.data))["claims_pending"]


def _leave_pending(install, monkeypatch, *texts):
    with monkeypatch.context() as m:
        _break_claims(m, install)
        return _batch(install, *texts)


def test_the_next_ingest_that_works_brings_the_claims_back(install, monkeypatch):
    install.ingest(_NO_FACT)
    out = _leave_pending(install, monkeypatch, _FACT, "Bob uses Rust.", "Carol uses Go.")
    assert out["claim_failures"] == 3 and len(install.vmem().archived_rows("a")) == 4
    assert _stats(install) == 3
    assert run(api.dashboard_stats(scope="b", data_dir=install.data))["claims_pending"] == 0
    rows = _vector_rows(install)
    install.ingest("Dan uses Java.")
    assert _stats(install) == 0 and _claims(install) == 4
    assert _vector_rows(install)[:-1] == rows  # claims only, never a vector


def test_a_restart_brings_the_claims_back(install, monkeypatch):
    _leave_pending(install, monkeypatch, _FACT, "Bob uses Rust.", "Carol uses Go.")
    install.open()
    assert _stats(install) == 0 and _claims(install) == 3


def test_one_call_restores_at_most_twenty(install, monkeypatch):
    _leave_pending(install, monkeypatch, *[f"Person{n} uses Python." for n in range(25)])
    assert _stats(install) == 25
    install.ingest("Dan uses Java.")
    assert _stats(install) == 5
    install.ingest("Eve uses Ruby.")
    assert _stats(install) == 0


def test_opening_the_stores_restores_at_most_its_bound(install, monkeypatch):
    monkeypatch.setattr(api, "_RESTORE_AT_OPEN", 2, raising=False)
    _leave_pending(install, monkeypatch, _FACT, "Bob uses Rust.", "Carol uses Go.")
    install.open()
    assert _stats(install) == 1


def test_pending_turns_come_back_oldest_first_by_number(install, monkeypatch):
    _leave_pending(install, monkeypatch, *[f"Person{n} uses Python." for n in range(12)])
    real, order = ClaimStore.add_turn, []

    async def _record(self, span_id, *args, **kwargs):
        order.append(span_id)
        return await real(self, span_id, *args, **kwargs)

    monkeypatch.setattr(ClaimStore, "add_turn", _record)
    install.open()
    assert len(order) == 12 and order == sorted(order) and order[-1] > 9


def test_bad_and_orphaned_keys_block_nothing(install, monkeypatch):
    _leave_pending(install, monkeypatch, _FACT)
    vmem = install.vmem()
    vmem.set_claims_pending(0, "a")  # no archive row has this id
    bad = [("claims_pending:x", "{}"), ("claims_pending:7", "not json"),
           ("claims_pending:8", "[1]"), ("claims_pending:6", '{"v": 2, "agent": "a"}')]
    vmem._conn.executemany("INSERT OR REPLACE INTO store_meta VALUES (?, ?)", bad)
    vmem._conn.commit()
    monkeypatch.setattr(api, "_RESTORE_AT_OPEN", 2, raising=False)
    install.open()
    assert _claims(install) == 1
    assert _stats(install) == 0
    left = install.vmem()._conn.execute(
        "SELECT key FROM store_meta WHERE key LIKE 'claims_pending:%' ORDER BY key"
    )
    assert [r[0] for r in left] == sorted(k for k, _ in bad)


def test_a_turn_that_fails_again_ends_the_pass(install, monkeypatch, caplog):
    _leave_pending(install, monkeypatch, _FACT, "Bob uses Rust.")
    tries = []

    async def _locked(self, *args, **kwargs):
        tries.append(args)
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ClaimStore, "add_turn", _locked)
    caplog.clear()
    install.open()
    assert len(tries) == 1 and _stats(install) == 2
    assert len(_warnings(caplog, "could not be restored")) == 1


def test_an_error_in_the_pass_does_not_stop_the_stores_opening(install, monkeypatch, caplog):
    _leave_pending(install, monkeypatch, _FACT)

    async def _broken(self, *args, **kwargs):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(ClaimStore, "covered_span_ids", _broken)
    caplog.clear()
    install.open()
    assert _stats(install) == 1
    assert len(_warnings(caplog, "open: the claims store cannot be read")) == 1


@pytest.mark.parametrize("batch", [False, True])
def test_a_turn_sent_again_while_it_is_embedded_gets_one_vector(install, monkeypatch, batch):
    """The second one comes from another process: own connections, own locks."""

    async def _send():
        if batch:
            items = [{"id": "s1", "text": _FACT}]
            return await api.ingest_batch(items, agent="a", data_dir=install.data)
        turn = {"role": "user", "content": _FACT, "source_id": "s1"}
        return await api.ingest(turn, agent="a", data_dir=install.data)

    async def _both():
        first = await api._ensure_stores(install.data)
        started, go = asyncio.Event(), asyncio.Event()
        embed = first["vector"]._embed_row

        async def _slow(text):
            started.set()
            await go.wait()
            return await embed(text)

        monkeypatch.setattr(first["vector"], "_embed_row", _slow)
        task = asyncio.create_task(_send())
        await started.wait()
        monkeypatch.setattr(api, "_stores_cache", {})
        monkeypatch.setattr(api, "_ingest_locks", {})
        try:
            await asyncio.wait_for(_send(), 30)
            seen_early = _spans_of(first)
        finally:
            go.set()
            await task
        after = _spans_of(first)
        for stores in (first, *api._stores_cache.values()):
            await stores["vector"].close()
            await stores["archive"].close()
        api._stores_cache.clear()
        return seen_early, after

    seen_early, after = run(_both())
    assert len(seen_early) == 1, "the second one did not repair the turn"
    assert after == seen_early
    assert (_archived(install), _claims(install)) == (1, 1)


def _spans_of(stores):
    rows = stores["vector"]._conn.execute("SELECT metadata_json FROM vector_memory")
    return [json.loads(r["metadata_json"])["archive_span_id"] for r in rows]


def test_a_turn_that_has_its_claims_is_no_failure_later_in_the_call(install, monkeypatch):
    first = {"role": "user", "content": _FACT, "source_id": "s1"}
    tries = []
    write = ClaimStore.add_turn

    async def _second_fails(self, *args, **kwargs):
        tries.append(args)
        if len(tries) > 1:
            raise sqlite3.OperationalError("database is locked")
        return await write(self, *args, **kwargs)

    async def _no_vector(text):
        return []

    monkeypatch.setattr(ClaimStore, "add_turn", _second_fails)
    monkeypatch.setattr(install.vmem(), "_embed_row", _no_vector)
    result = install.ingest([first, "Bob uses Rust.", first])
    assert result["claim_failures"] == 1
    assert _stats(install) == 1


def test_reindex_counts_turns_whose_claims_cannot_be_looked_up(install, monkeypatch):
    install.ingest(_FACT)
    install.ingest(_NO_FACT)

    async def _broken(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ClaimStore, "claimed_span_ids", _broken)
    monkeypatch.setattr(ClaimStore, "add_turn", _broken)
    result = install.reindex()
    assert (result["claim_failures"], result["reindexed_ok"]) == (2, True)
    assert _stats(install) == 2


def test_a_retry_shows_no_words_that_were_hidden_in_a_later_copy(install, monkeypatch):
    """The hidden row has its own archive id: a batch archived the turn again."""
    _send_failing(install, monkeypatch)
    items = [{"id": "s1", "text": _FACT}]
    run(api.ingest_batch(items, agent="a", data_dir=install.data))
    ((row_id, _, _),) = _vector_rows(install)
    run(install.vmem().supersede(row_id))
    assert _send(install)["vector_id"] is None
    assert install.found() == [] and len(_vector_rows(install)) == 2
    assert len(run(install.vmem().list_hidden("a"))) == 2


def test_a_retry_that_raises_does_not_stop_the_later_turns(install):
    turns = [
        {"role": "user", "content": "broken \ud800 text", "source_id": "s1"},
        {"role": "user", "content": _FACT, "source_id": "s2"},
    ]
    with pytest.raises(UnicodeEncodeError):
        install.ingest(turns)
    assert _archived(install) == 1
    out = install.ingest(turns)
    assert (out["archived"], out["vector_failures"]) == (1, 1)
    assert _archived(install) == 2 and install.found() == [_FACT]


def test_a_turn_is_archived_when_the_vector_file_cannot_be_read(install, monkeypatch):
    def _unreadable(*args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(vector_memory, "_RowsFromNow", _unreadable)
    assert install.ingest(_FACT)["archived"] == 1
    assert _archived(install) == 1


def test_reconcile_adds_no_row_beside_the_one_a_retry_added(install, monkeypatch):
    _send_failing(install, monkeypatch)
    vmem = install.vmem()
    embed, calls = vmem._embed_row, []

    async def _retried_meanwhile(text):
        calls.append(text)
        if len(calls) == 1:
            await api.ingest(_TURN, agent="a", data_dir=install.data)
        return await embed(text)

    monkeypatch.setattr(vmem, "_embed_row", _retried_meanwhile)
    install.reconcile(repair=True)
    assert len(calls) == 2
    assert len(_vector_rows(install)) == 1


def test_a_restore_pass_ends_after_a_few_seconds(install, monkeypatch):
    _leave_pending(install, monkeypatch, _FACT, "Bob uses Rust.", "Carol uses Go.")
    monkeypatch.setattr(api, "_RESTORE_SECONDS", 0, raising=False)
    install.open()
    assert _stats(install) == 2
