"""reconcile looks again before it writes: others may change the store while it embeds."""

from __future__ import annotations

import inspect

import pytest

from taosmd import api, secret_filter

from .test_reindex_repair import (
    _T0,
    _X,
    _archive_only,
    _build,
    _model_arrives,
    _same,
    _second_process,
    install,  # noqa: F401  (fixture)
    run,
)


def _while_embedding(monkeypatch, vmem, act):
    """Run ``act`` once, after reconcile read the store and before it writes.

    ``act`` runs inside the event loop, so it may return something to await.
    """
    real, left = vmem._embed_row, [act]

    async def _embed(text):
        vector = await real(text)
        if left:
            done = left.pop()()
            if inspect.isawaitable(done):
                await done
        return vector

    monkeypatch.setattr(vmem, "_embed_row", _embed)
    return left


def _write(vmem, sql, *params):
    vmem._conn.execute(sql, params)
    vmem._conn.commit()


@pytest.fixture
def other(install, monkeypatch):  # noqa: F811
    """Opens the store as a second process does."""
    _model_arrives(install, monkeypatch)
    opened = []

    def _open():
        opened.append(_second_process(install))
        return opened[-1]

    yield _open
    for vmem in opened:
        run(vmem.close())


def test_a_memory_hidden_after_the_scan_does_not_come_back(install, monkeypatch, other):  # noqa: F811
    # Turn 0 has an old row without an archive id, turn 1 has no row.
    _build(install, ("p1", "p1"), old=[0], gone=[1])
    second = other()
    left = _while_embedding(
        monkeypatch,
        install.vmem(),
        lambda: _write(second, "UPDATE vector_memory SET valid_to = 1 WHERE text = ?", _X),
    )
    out = install.reconcile(repair=True)
    assert not left
    assert (out["missing"], out["readded"], out["checked_ok"]) == (1, 0, False)
    assert out["unclear_hidden"] == 1
    assert _same(install) == [(0, "p1", True)]
    assert install.found() == []

    install.reconcile(repair=True)
    assert _same(install) == [(0, "p1", True)]
    assert install.found() == []


def test_an_old_row_added_after_the_scan_stops_the_turn(install, monkeypatch, other):  # noqa: F811
    _build(install, ("p1", "p1"), gone=[1])
    second = other()
    meta = {"agent": "a", "project": "p1", "timestamp": _T0 + 1}  # no archive id
    left = _while_embedding(monkeypatch, install.vmem(), lambda: second.add(_X, meta))
    out = install.reconcile(repair=True)
    assert not left
    assert (out["missing"], out["readded"]) == (1, 0)
    assert _same(install) == [(0, "p1", False), (1, "p1", False)]

    out = install.reconcile(repair=True)
    assert (out["missing"], out["checked_ok"]) == (0, True)


def test_a_change_to_other_words_stops_nothing(install, monkeypatch, other):  # noqa: F811
    _build(install, ("p1", "p1"), old=[0], gone=[1])
    old_style = {"agent": "a", "project": "p1"}  # no archive id, like turn 0
    run(install.vmem().add("other words", old_style))
    second = other()

    def _others_change():
        _write(second, "UPDATE vector_memory SET valid_to = 1 WHERE text = 'other words'")
        return second.add("new words", old_style)

    left = _while_embedding(monkeypatch, install.vmem(), _others_change)
    out = install.reconcile(repair=True)
    assert not left
    assert (out["missing"], out["readded"]) == (1, 1)
    assert _same(install) == [(0, "p1", False), (1, "p1", False)]


def test_two_repairs_at_once_add_and_count_each_turn_once(install, monkeypatch, other):  # noqa: F811
    install.ingest("turn one")
    metas = {text: _archive_only(install, text) for text in ("turn two", "turn three")}
    second = other()
    stores = api._stores_cache[install.data]
    outs = []

    async def _second_run():
        # The first run has read the store and holds its own VectorMemory.
        monkeypatch.setitem(stores, "vector", second)
        outs.append(await api.reconcile(agent="a", data_dir=install.data, repair=True))
        monkeypatch.setitem(stores, "vector", first)

    first = install.vmem()
    left = _while_embedding(monkeypatch, first, _second_run)
    outs.append(install.reconcile(repair=True))
    assert not left and len(outs) == 2
    assert set(install.rows()) == {"turn one", *metas}  # fails on a doubled text
    assert sum(out["readded"] for out in outs) == 2


def test_an_older_repair_keeps_the_newer_number_of_unclear_turns(install, monkeypatch, other):  # noqa: F811
    # One old hidden row and two turns it can stand for: one is unclear.
    _build(install, ("p1", "p1"), gone=[0], old=[1], hide=[1])
    _archive_only(install, "missing words")
    second = other()

    def _restored_and_counted():
        _write(second, "UPDATE vector_memory SET valid_to = NULL WHERE text = ?", _X)
        second.set_unclear_hidden("a", 0)

    left = _while_embedding(monkeypatch, install.vmem(), _restored_and_counted)
    out = install.reconcile(repair=True)
    assert not left
    assert out["unclear_hidden"] == 0
    assert install.vmem().unclear_hidden() == second.unclear_hidden() == {}


@pytest.mark.parametrize("unclear", [0, 1])
def test_a_repair_leaves_the_store_open_for_others(install, other, unclear):  # noqa: F811
    _build(install, ("p1", "p1"), gone=[0], old=[1], hide=[1] if unclear else [])
    second = other()
    for _ in range(2):  # the second time the number is unchanged
        assert install.reconcile(repair=True)["unclear_hidden"] == unclear
        assert not install.vmem()._conn.in_transaction
        second._conn.execute("PRAGMA busy_timeout = 0")
        _write(second, "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('t', '1')")


def test_a_repair_of_fifty_turns_is_as_before(install, other):  # noqa: F811
    install.ingest("here from the start")
    texts = {f"turn {n}" for n in range(50)}
    for text in sorted(texts):
        _archive_only(install, text)
    out = install.reconcile(repair=True)
    assert (out["missing"], out["readded"], out["checked_ok"]) == (50, 50, False)
    assert set(install.rows()) == texts | {"here from the start"}
    out = install.reconcile(repair=True)
    assert (out["missing"], out["readded"], out["checked_ok"]) == (0, 0, True)


@pytest.mark.parametrize("hidden", ["before the run", "during the run"])
def test_no_words_are_filtered_under_the_write_lock(install, monkeypatch, other, hidden):  # noqa: F811
    # Filtering the words of many turns takes seconds, and others must wait.
    early = hidden == "before the run"
    _build(install, ("p1", "p1", "p1"), old=[0], gone=[1, 2], hide=[0] if early else [])
    _archive_only(install, "missing words")
    second, vmem = other(), install.vmem()
    left = [] if early else _while_embedding(
        monkeypatch,
        vmem,
        lambda: _write(second, "UPDATE vector_memory SET valid_to = 1 WHERE text = ?", _X),
    )
    real, locked = secret_filter.redact_secrets, []

    def _redact(text):
        locked.append(vmem._conn.in_transaction)
        return real(text)

    monkeypatch.setattr(secret_filter, "redact_secrets", _redact)
    assert install.reconcile(repair=True)["unclear_hidden"] > 0
    assert not left
    assert locked and not any(locked)
