"""Strict recall and turns whose claims could not be written yet."""

# ruff: noqa: F811 - `install` is a fixture of test_reindex_repair

from __future__ import annotations

import sqlite3

import pytest

from taosmd import api
from taosmd.vector_memory import VectorMemory

from ..test_claims_restored import (  # noqa: F401 - install is a fixture
    _FACT,
    _NO_FACT,
    _break_claims,
    _claims,
    _pending,
    _warnings,
    install,
    run,
)


def _found(install, query, prefer, **kw):
    hits = run(api.search(query, agent="a", data_dir=install.data, prefer_verified=prefer, **kw))
    return [h["text"] for h in hits]


def _pending_turn(install, monkeypatch, text):
    """A stored turn whose claims write failed."""
    with monkeypatch.context() as broken:
        _break_claims(broken, install)
        install.ingest(text)
    # What a failed write leaves behind, also for a text without a fact.
    span = _claims_span(install)
    install.vmem().set_claims_pending(span, "a")
    assert (_claims(install), len(_pending(install))) == (0, 1)


def _claims_span(install):
    archive = run(api._ensure_stores(install.data))["archive"]
    return archive._conn.execute("SELECT MAX(id) FROM archive_index").fetchone()[0]


def test_a_pending_turn_with_a_fact_is_not_in_a_strict_search(install, monkeypatch):
    _pending_turn(install, monkeypatch, _FACT)
    assert _found(install, _FACT, "strict") == []


def test_a_pending_turn_is_not_in_a_strict_bm25_search(install, monkeypatch):
    _pending_turn(install, monkeypatch, _FACT)
    assert _found(install, _FACT, "off", mode="bm25") == [_FACT]
    assert _found(install, _FACT, "strict", mode="bm25") == []


def test_claims_restored_during_a_strict_search_do_not_show_the_turn(install, monkeypatch):
    _pending_turn(install, monkeypatch, _FACT)
    stores = run(api._ensure_stores(install.data))
    read = stores["claims"].statuses_for_spans

    async def _restored_right_after(spans):
        found = await read(spans)
        await api._restore_pending(stores, 10, "test")
        return found

    monkeypatch.setattr(stores["claims"], "statuses_for_spans", _restored_right_after)
    assert _found(install, _FACT, "strict") == []
    assert _pending(install) == {}


@pytest.mark.parametrize("mode", ["prefer_verified", "off"])
def test_a_pending_turn_is_in_every_other_search(install, monkeypatch, mode):
    _pending_turn(install, monkeypatch, _FACT)
    assert _found(install, _FACT, mode) == [_FACT]


def test_a_pending_turn_without_a_fact_stays_in_a_strict_search(install, monkeypatch):
    _pending_turn(install, monkeypatch, _NO_FACT)
    assert _found(install, _NO_FACT, "strict") == [_NO_FACT]


def test_a_supported_claim_counts_more_than_the_pending_note(install):
    install.ingest(_FACT)
    claims = run(api._ensure_stores(install.data))["claims"]
    ids = [r["id"] for r in claims._conn.execute("SELECT id FROM claims")]
    assert ids
    for claim in ids:
        run(claims.set_status(claim, "supported", verifier_model="m", now=1.0))
    install.vmem().set_claims_pending(_claims_span(install), "a")
    assert _found(install, _FACT, "strict") == [_FACT]


def test_an_unreadable_pending_list_is_logged_and_the_search_answers(install, monkeypatch, caplog):
    _pending_turn(install, monkeypatch, _FACT)

    def _locked(self, agent=None):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(VectorMemory, "claims_pending", _locked)
    assert _found(install, _FACT, "strict") == [_FACT]
    assert len(_warnings(caplog, "still lack claims")) == 1
