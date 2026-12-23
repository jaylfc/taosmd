"""A turn whose claims could not be written stays stored, is counted and is remembered."""

# ruff: noqa: F811 - `install` is a fixture of test_reindex_repair

from __future__ import annotations

import json
import logging
import sqlite3

import pytest

from taosmd import api, cli, config, store_probe, sync_merge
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
