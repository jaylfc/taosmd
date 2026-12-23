"""The end of one reindex must not mark another, unfinished one as done."""

from __future__ import annotations

import json

import pytest

from taosmd import api, cli

from .test_reconcile_races import _while_embedding, other  # noqa: F401 - other is a fixture
from .test_reindex_repair import install, run  # noqa: F401 - install is a fixture


def _unfinished(install):  # noqa: F811
    return install.vmem().reindex_needed("a")["unfinished"]


def _state(vmem):
    return json.loads(vmem._read_meta("reindex:a"))


def _in_the_last_embedding(monkeypatch, act):
    """Run ``act`` once, after reindex added its last turn and before it ends."""
    real, left = api._add_vector, [act]

    async def _add(vmem, text, meta, *since):
        out = await real(vmem, text, meta, *since)
        if text == "turn two" and left:
            await left.pop()()
        return out

    monkeypatch.setattr(api, "_add_vector", _add)
    return left


@pytest.fixture
def two_turns(install, other):  # noqa: F811
    install.ingest("turn one")
    install.ingest("turn two")
    return install


def test_a_late_end_leaves_the_newer_attempt_unfinished(two_turns, other):  # noqa: F811
    first, second = other(), other()
    a = run(first.begin_reindex("a"))[2]
    b = run(second.begin_reindex("a"))[2]
    # 0.5.152 reads only `pending`, so it can take the store back.
    assert _state(second) == {"pending": True, "attempt": b} and a != b
    assert first.finish_reindex("a", 5, a) is False
    assert _state(first)["pending"] and _unfinished(two_turns)
    assert second.finish_reindex("a", 5, b) is True
    assert _state(second) == {"pending": False, "upto": 5}
    assert not _unfinished(two_turns)
    # All attempts are done, so the late one has nothing left to repeat.
    assert first.finish_reindex("a", 1, a) is True
    assert _state(first) == {"pending": False, "upto": 5}


def test_the_end_of_a_reindex_covers_its_turns_after_reconcile_ended_it(two_turns, other):  # noqa: F811
    """Reconcile read an older archive, so its end covers fewer turns."""
    owner, reconcile, late = two_turns.vmem(), other(), other()
    attempt = run(owner.begin_reindex("a"))[2]
    assert reconcile.finish_reindex("a", 1, attempt) is True
    turn = {"agent": "a", "archive_span_id": 2}
    row = run(owner.add("turn two", turn))
    assert owner.finish_reindex("a", 2, attempt) is True
    assert _state(owner) == {"pending": False, "upto": 2}
    owner._conn.execute("UPDATE vector_memory SET valid_to = 1 WHERE id = ?", (row,))
    owner._conn.commit()
    # An older run that was still embedding the turn must not show it again.
    assert run(late.add("turn two", turn)) == row


def test_a_reindex_overtaken_by_one_that_was_cut_short_says_so(
    two_turns, other, monkeypatch, caplog  # noqa: F811
):
    second = other()
    left = _in_the_last_embedding(monkeypatch, lambda: second.begin_reindex("a"))
    out = two_turns.reindex()
    assert not left
    assert out["failed"] == 0
    assert (out["reindexed_ok"], out.get("overtaken")) == (False, True)
    assert "another reindex of agent a" in caplog.text
    assert _unfinished(two_turns)
    assert two_turns.rows() == {}  # the second one cleared them

    out = two_turns.reindex()
    assert out["reindexed_ok"] is True and "overtaken" not in out
    assert not _unfinished(two_turns)
    assert set(two_turns.rows()) == {"turn one", "turn two"}


def test_an_older_reindex_does_not_show_a_turn_hidden_meanwhile(
    two_turns, other, monkeypatch  # noqa: F811
):
    """A newer reindex added the turns, reconcile ended it after reading an older
    archive, and then the turns were hidden: the older run must add neither."""
    second = other()

    async def _newer_run():
        attempt = (await second.begin_reindex("a"))[2]
        for span, text in enumerate(("turn one", "turn two"), 1):
            row = await second.add(text, {"agent": "a", "archive_span_id": span})
            await second.supersede(row, agent="a")
        assert second.finish_reindex("a", 0, attempt) is True

    real, left = api._add_vector, [_newer_run]

    async def _add(*args):  # the older run has cleared the rows by now
        if left:
            await left.pop()()
        return await real(*args)

    monkeypatch.setattr(api, "_add_vector", _add)
    out = two_turns.reindex()
    assert not left
    assert out["failed"] == 0
    hidden = [r["hidden"] for r in second._rows_of("a", "TRUE")]
    assert hidden == [True, True]
    assert two_turns.found() == []


def test_a_row_deleted_after_it_was_seen_stands_for_no_turn(two_turns, other):  # noqa: F811
    vmem, second = two_turns.vmem(), other()
    since = vmem.rows_from_now("a")
    turn = {"agent": "a", "archive_span_id": 3}
    row = run(second.add("turn three", turn))
    assert since.row_of(3) == row
    second._conn.execute("DELETE FROM vector_memory WHERE id = ?", (row,))
    second._conn.commit()
    added = run(vmem.add("turn three", turn, since=since))
    assert added not in (-1, row)
    assert "turn three" in two_turns.rows()


@pytest.mark.parametrize("overtaken", [True, False])
def test_a_reindex_with_a_failed_turn_also_says_it_was_overtaken(
    two_turns, other, monkeypatch, overtaken  # noqa: F811
):
    second, real, left = other(), api._add_vector, [1]

    async def _add(vmem, text, meta, *since):
        if text != "turn two":
            return await real(vmem, text, meta, *since)
        if overtaken and left:
            left.pop()
            await second.begin_reindex("a")
        return -1

    monkeypatch.setattr(api, "_add_vector", _add)
    out = two_turns.reindex()
    assert (out["failed"], out["reindexed_ok"]) == (1, False)
    assert out.get("overtaken", False) is overtaken
    assert _unfinished(two_turns)  # a failed run never ends the rebuild


@pytest.mark.parametrize("unclear", [0, 1])
def test_the_command_line_names_an_overtaken_reindex(two_turns, monkeypatch, capsys, unclear):
    real = api.reindex

    async def _reindex(**kwargs):
        return {**await real(**kwargs), "reindexed_ok": False, "overtaken": True,
                "unclear_hidden": unclear}

    monkeypatch.setattr(api, "reindex", _reindex)
    assert cli.main(["--data-dir", two_turns.data, "reindex", "--agent", "a"]) == 1
    printed = capsys.readouterr().out
    assert "MISMATCH" in printed and "another reindex of this agent" in printed


@pytest.mark.parametrize("when", ["before the rows are read", "while it embeds"])
def test_reconcile_does_not_end_a_reindex_that_began_after_it_looked(
    two_turns, other, monkeypatch, when  # noqa: F811
):
    vmem, second = two_turns.vmem(), other()
    run(vmem.begin_reindex("a"))  # cut short: reconcile may end this one
    if when == "while it embeds":
        left = _while_embedding(monkeypatch, vmem, lambda: second.begin_reindex("a"))
    else:
        # All rows are back, so nothing is missing and nothing is embedded.
        two_turns.reconcile(repair=True)
        run(vmem.begin_reindex("a"))
        for n, text in enumerate(("turn one", "turn two")):
            run(second.add(text, {"agent": "a", "archive_span_id": n + 1}))
        real, left = vmem._rows_of, [1]

        def _rows(*args):
            rows = real(*args)
            if left:
                left.pop()
                newer = json.dumps({"pending": True, "attempt": "newer"})
                second._write_meta("reindex:a", newer)
                second._conn.commit()
            return rows

        monkeypatch.setattr(vmem, "_rows_of", _rows)
    out = two_turns.reconcile(repair=True)
    assert not left
    assert "attempt" not in out
    assert out["unfinished"] is True
    assert _unfinished(two_turns)


def test_reconcile_ends_the_reindex_that_was_cut_short(two_turns):
    run(two_turns.vmem().begin_reindex("a"))
    out = two_turns.reconcile(repair=True)
    assert (out["readded"], out["unfinished"]) == (2, False)
    assert "attempt" not in out
    assert not _unfinished(two_turns)


@pytest.mark.parametrize("command", ["reconcile", "reindex"])
def test_a_reindex_cut_short_in_0_5_152_can_be_finished(two_turns, command):
    vmem = two_turns.vmem()
    run(vmem.begin_reindex("a"))
    vmem._write_meta("reindex:a", json.dumps({"pending": True}))
    vmem._conn.commit()
    two_turns.open()
    assert _unfinished(two_turns)
    two_turns.reindex() if command == "reindex" else two_turns.reconcile(repair=True)
    assert not _unfinished(two_turns)
    assert set(two_turns.rows()) == {"turn one", "turn two"}
