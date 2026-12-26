"""A turn that lost its vector does not come back visibly when its words were hidden.

Every hide here goes through the calls a person makes, never through ``valid_to``.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time

import pytest

from taosmd import admin, api, cli, vector_memory
from taosmd.collections import _supersede_collection_rows
from taosmd.sync_merge import merge_vectors

from .test_reconcile_races import _while_embedding, other  # noqa: F401 - other is a fixture
from .test_reindex_repair import install, run  # noqa: F401 - install is a fixture

X = "the door code is four two four two"
REPAIRS = ["reconcile", "reindex"]


def _turns(install, *texts, agent="a", **kwargs):  # noqa: F811
    for text in texts:
        install.ingest(text, agent=agent, **kwargs)


def _state(install, agent="a"):  # noqa: F811
    """``{archive id: hidden}``; fails on a turn with two rows."""
    rows = install.vmem().rows_of(agent, "TRUE")
    out = {r["span"]: r["hidden"] for r in rows}
    assert len(out) == len(rows)
    return out


def _row(install, span, agent="a"):  # noqa: F811
    return next(r["id"] for r in install.vmem().rows_of(agent, "TRUE") if r["span"] == span)


def _meta(install, span):  # noqa: F811
    return json.loads(install.vmem()._conn.execute(
        "SELECT metadata_json FROM vector_memory WHERE id = ?", (_row(install, span),)
    ).fetchone()[0])


def _lose(install, span):  # noqa: F811
    """The turn is archived, its vector is gone (the embedder was down)."""
    vmem = install.vmem()
    vmem._conn.execute("DELETE FROM vector_memory WHERE id = ?", (_row(install, span),))
    vmem._conn.commit()
    install.open()


def _hide(install, span, agent="a"):  # noqa: F811
    assert run(install.vmem().supersede(_row(install, span, agent), agent=agent))


def _repair(install, how):  # noqa: F811
    return install.reindex() if how == "reindex" else install.reconcile(repair=True)


def _cut_short(install):  # noqa: F811
    """A reindex that stops right after it cleared the rows."""

    async def _stop(*args):
        raise RuntimeError("cut short")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(api, "_add_vector", _stop)
        with pytest.raises(RuntimeError, match="cut short"):
            install.reindex()
    install.open()


@pytest.fixture
def lost(install):  # noqa: F811
    """Two turns with the same words: the first is hidden, the second lost its row."""
    _turns(install, X, X)
    _lose(install, 2)
    _hide(install, 1)
    return install


@pytest.mark.parametrize("how", REPAIRS)
def test_a_missing_turn_with_hidden_words_is_added_hidden(lost, how):
    out = _repair(lost, how)
    assert _state(lost) == {1: True, 2: True}
    assert lost.found() == []
    assert (out["added_hidden"], out["readded"]) == (1, 0)
    if how == "reindex":
        assert (out["failed"], out["reindexed_ok"]) == (0, True)
    again = lost.reconcile(repair=True)
    assert (again["missing"], again["added_hidden"], again["unfinished"]) == (0, 0, False)
    listed = {r["id"]: r["reason"] for r in run(lost.vmem().list_hidden("a"))}
    assert listed[_row(lost, 2)] == "same words hidden"
    ref = lost.vmem()._conn.execute(
        "SELECT ref FROM supersede_audit WHERE row_id = ?", (_row(lost, 2),)
    ).fetchall()
    assert [r["ref"] for r in ref] == [str(_row(lost, 1))]


@pytest.mark.parametrize("hide_when", ["before", "while it embeds"])
def test_a_retry_adds_a_turn_with_hidden_words_hidden(install, monkeypatch, other, hide_when):  # noqa: F811
    _turns(install, X)
    item = {"role": "user", "content": X, "source_id": "s2"}
    _turns(install, item)
    _lose(install, 2)
    if hide_when == "before":
        _hide(install, 1)
    else:
        second, row = other(), _row(install, 1)
        left = _while_embedding(monkeypatch, install.vmem(), lambda: second.supersede(row, agent="a"))
    out = install.ingest(item)
    assert hide_when == "before" or not left
    assert (out["duplicate"], out["vector_id"]) == (True, None)
    assert "degraded" not in out
    assert _state(install) == {1: True, 2: True}
    assert install.found() == []
    again = install.ingest(item)
    assert (again["archived"], again["vector_id"]) == (0, None)
    assert "degraded" not in again
    assert _state(install) == {1: True, 2: True}


@pytest.mark.parametrize("how", REPAIRS)
def test_the_searched_words_of_a_hide_count_for_a_turn_with_other_words(install, how):  # noqa: F811
    _turns(install, f"note: {X}", f"remember, {X}!", "nothing to hide")
    _lose(install, 2)
    _lose(install, 3)
    assert len(run(install.vmem().supersede_matching(X, agent="a"))) == 1
    out = _repair(install, how)
    assert _state(install) == {1: True, 2: True, 3: False}
    assert install.found() == ["nothing to hide"]
    assert out["added_hidden"] == 1


def test_a_reindex_cut_short_and_run_again_still_hides_the_missing_turn(lost):
    _turns(lost, "other words")
    _cut_short(lost)
    out = lost.reconcile(repair=True)  # leaves the turn alone
    assert (out["readded"], out["added_hidden"], out["unfinished"]) == (1, 0, True)
    assert _state(lost) == {1: True, 3: False}
    _cut_short(lost)
    out = lost.reindex()
    assert (out["added_hidden"], out["reindexed_ok"]) == (1, True)
    assert _state(lost) == {1: True, 2: True, 3: False}
    assert lost.found() == ["other words"]
    keys = [r[0] for r in lost.vmem()._conn.execute("SELECT key FROM store_meta")]
    assert not [k for k in keys if k.startswith("reindex_missing")]


def _cut_short_by_0_5_152(install):  # noqa: F811
    """That version noted neither the attempt nor which turns had a row."""
    _cut_short(install)
    conn = install.vmem()._conn
    conn.execute("DELETE FROM store_meta WHERE key = 'reindex_missing:a'")
    conn.execute("UPDATE store_meta SET value = ? WHERE key = 'reindex:a'", ('{"pending": true}',))
    conn.commit()
    install.open()


@pytest.mark.parametrize("cut_again", [False, True])
@pytest.mark.parametrize("by_id", [False, True])
def test_a_reindex_cut_short_by_an_older_version(install, by_id, cut_again):  # noqa: F811
    """Whether turn 2 had a visible row is not known: it comes back hidden,
    unless the person hid one single row."""
    _turns(install, X)
    if by_id:
        _hide(install, 1)
    else:
        assert len(run(install.vmem().supersede_matching(X, agent="a"))) == 1
    _turns(install, "other words")
    archived = install.admin_args()["stores"]["archive"]._conn
    _turns(install, X)
    turn = archived.execute(
        "SELECT id FROM archive_index WHERE agent_name = 'a' AND "
        "json_extract(data_json, '$.content') = ? ORDER BY id DESC LIMIT 1",
        (X,),
    ).fetchone()[0]
    archived.execute("UPDATE archive_index SET timestamp = timestamp - 3600 WHERE id = ?", (turn,))
    archived.commit()
    _cut_short_by_0_5_152(install)
    if cut_again:
        _cut_short(install)
    out = install.reindex()
    assert _state(install) == {1: True, 2: False, 3: not by_id}
    assert (out["added_hidden"], out["failed"]) == (int(not by_id), 0)
    assert out["reindexed_ok"]


def test_hides_that_keep_coming_neither_stop_nor_escape_an_add(install, monkeypatch, other):  # noqa: F811
    hidden_words = vector_memory._HiddenWords
    noise = [f"noise {n}" for n in range(hidden_words.TRIES - 1)]
    _turns(install, X, X, *noise)
    _lose(install, 2)
    second = other()
    # The words themselves are hidden last, after the last read without the lock.
    rows = [_row(install, span) for span in (*range(3, 3 + len(noise)), 1)]
    read = hidden_words.refresh

    def _refresh(self):
        read(self)
        if rows and not self._conn.in_transaction:
            with pytest.raises(StopIteration) as done:  # inside the loop of reconcile
                second.supersede(rows.pop(0), agent="a").send(None)
            assert done.value.value

    monkeypatch.setattr(hidden_words, "refresh", _refresh)
    out = install.reconcile(repair=True)
    assert not rows
    assert out["added_hidden"] == 1
    assert _state(install)[2] is True


@pytest.mark.parametrize("how", REPAIRS)
def test_the_commands_say_that_a_turn_was_added_hidden(lost, how, capsys):
    assert cli.main(["--data-dir", lost.data, how, "--agent", "a"]) == 0
    printed = capsys.readouterr().out
    assert "1 missing turn(s) were added as hidden rows" in printed
    assert "taosmd supersede --list-hidden --agent a" in printed


@pytest.mark.parametrize("how", REPAIRS)
def test_restore_brings_the_added_turn_back(lost, how, capsys):
    _repair(lost, how)
    a, b = _row(lost, 1), _row(lost, 2)
    args = ["--data-dir", lost.data, "supersede"]
    assert cli.main([*args, "--restore", str(a)]) == 0
    printed = capsys.readouterr().out
    assert "same words, still hidden" in printed and str(b) in printed
    assert _state(lost) == {1: False, 2: True}
    assert cli.main([*args, "--restore", str(b)]) == 0
    assert "still hidden" not in capsys.readouterr().out
    assert _state(lost) == {1: False, 2: False}
    assert lost.found() == [X, X]
    assert not {"hidden_with", "hidden_by"} & _meta(lost, 2).keys()


def test_restore_all_since_brings_both_back(lost):
    lost.reconcile(repair=True)
    assert len(run(lost.vmem().restore_all(since=time.time() - 60, agent="a"))) == 2
    assert lost.found() == [X, X]
    assert not {"hidden_with", "hidden_by"} & _meta(lost, 2).keys()


def test_a_shelf_taken_out_of_the_archive_brings_both_back(install):  # noqa: F811
    _turns(install, X, X)
    _lose(install, 2)
    run(admin.shelf_archive("a", expect_empty=False, **install.admin_args()))
    assert install.reconcile(repair=True)["added_hidden"] == 1
    assert _state(install) == {1: True, 2: True}
    out = run(admin.shelf_unarchive("a", **install.admin_args()))
    assert out["rows_restored"] == 2
    assert install.found() == [X, X]
    assert not {"hidden_with", "hidden_by"} & _meta(install, 2).keys()


def test_a_shelf_taken_out_of_the_archive_shows_no_words_the_person_hid(install):  # noqa: F811
    _turns(install, X, X, X)
    _lose(install, 2)
    _hide(install, 1)
    run(admin.shelf_archive("a", expect_empty=False, **install.admin_args()))  # hides turn 3
    install.reconcile(repair=True)
    run(admin.shelf_unarchive("a", **install.admin_args()))
    assert _state(install) == {1: True, 2: True, 3: False}


def test_the_hide_does_not_reach_another_machine(install, tmp_path):  # noqa: F811
    """The hide of turn 1 travels as before; that of the added turn 2 does not."""
    _turns(install, X, project="p1")
    _turns(install, X, project="p2")
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    _lose(install, 2)
    _hide(install, 1)
    install.reconcile(repair=True)
    assert _state(install) == {1: True, 2: True}
    install.close()
    merge_vectors(str(peer), str(here), peer_id="here")
    shutil.copy(peer, here)
    assert _state(install) == {1: True, 2: False}


def test_a_merge_keeps_the_note_on_an_added_hidden_row(install, tmp_path):  # noqa: F811
    _turns(install, X)
    _turns(install, X, project="p2")
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    with sqlite3.connect(peer) as conn:  # newer there: its metadata replaces ours
        conn.execute("UPDATE vector_memory SET created_at = created_at + 9999")
    conn.close()
    _lose(install, 2)
    _hide(install, 1)
    install.reconcile(repair=True)
    note = _meta(install, 2)["hidden_with"]
    install.close()
    merge_vectors(str(here), str(peer), peer_id="peer")
    assert _state(install) == {1: True, 2: True}
    assert _meta(install, 2)["hidden_with"] == note


def test_an_added_hidden_row_arrives_hidden_where_the_turn_is_unknown(install, tmp_path):  # noqa: F811
    _turns(install, X)
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    _turns(install, X, project="p2")
    _lose(install, 2)
    _hide(install, 1)
    install.reconcile(repair=True)
    install.close()
    merge_vectors(str(peer), str(here), peer_id="here")
    shutil.copy(peer, here)
    assert _state(install) == {1: True, 2: True}
    assert _meta(install, 2)["hidden_with"]["row"] is None


def _add_back(install, how, item=None):  # noqa: F811
    """Every way a missing turn is added again; returns the reply."""
    return install.ingest(item) if how == "ingest" else _repair(install, how)


@pytest.mark.parametrize("how", REPAIRS)
def test_words_said_after_a_hide_that_came_by_sync_stay_visible(install, tmp_path, how):  # noqa: F811
    """The merge is later than the message, the hide itself is not."""
    _turns(install, X)
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    with sqlite3.connect(peer) as conn:  # hidden there, not known here yet
        conn.execute("UPDATE vector_memory SET valid_to = ?", (time.time(),))
    conn.close()
    _turns(install, X, project="p2")  # said again here, after that
    install.close()
    assert merge_vectors(str(here), str(peer), peer_id="peer")["hid"] == 1
    _lose(install, 2)
    _repair(install, how)
    assert _state(install) == {1: True, 2: False}


@pytest.mark.parametrize("how", [*REPAIRS, "ingest"])
def test_an_archive_time_that_is_no_number_stops_nothing(install, how):  # noqa: F811
    item = {"role": "user", "content": X, "source_id": "s2"}
    _turns(install, X, item, "other words")
    _lose(install, 2)
    _lose(install, 3)
    _hide(install, 1)
    archived = install.admin_args()["stores"]["archive"]._conn
    archived.execute("UPDATE archive_index SET timestamp = 'last week' WHERE id = 2")
    archived.commit()
    _add_back(install, how, item)
    want = {1: True, 2: True} if how == "ingest" else {1: True, 2: True, 3: False}
    assert _state(install) == want  # it cannot be told when it was said: hidden


@pytest.mark.parametrize("note", [{"row": 1}, {"row": 1, "at": "x"}, "x"])
def test_a_broken_note_on_a_hidden_row_stops_no_reindex(install, note):  # noqa: F811
    """Rows of another machine come in as they are."""
    _turns(install, X, X, "other words")
    _lose(install, 2)
    _hide(install, 1)
    conn = install.vmem()._conn
    conn.execute(
        "UPDATE vector_memory SET metadata_json = json_set(metadata_json, '$.hidden_with', "
        "json(?)) WHERE id = 1", (json.dumps(note),),
    )
    conn.commit()
    install.open()
    assert install.reindex()["reindexed_ok"] is True
    assert _state(install) == {1: True, 2: True, 3: False}


def test_a_turn_that_cannot_be_added_stops_no_reindex(install, monkeypatch, caplog):  # noqa: F811
    _turns(install, "first", "second", "third")
    add = api._add_vector

    async def _add(vmem, text, *args):
        if text == "second":
            raise TypeError("bad turn")
        return await add(vmem, text, *args)

    with monkeypatch.context() as m:
        m.setattr(api, "_add_vector", _add)
        out = install.reindex()
    assert (out["readded"], out["failed"], out["reindexed_ok"]) == (2, 1, False)
    assert _state(install) == {1: False, 3: False}
    assert "archive id 2" in caplog.text and "second" not in caplog.text
    assert install.reconcile()["unfinished"] is True
    assert install.reindex()["reindexed_ok"] is True


def _forget_id(install, span):  # noqa: F811
    """The row as an early version wrote it, without its archive id."""
    conn = install.vmem()._conn
    conn.execute(
        "UPDATE vector_memory SET metadata_json = json_remove(metadata_json, "
        "'$.archive_span_id') WHERE id = ?", (_row(install, span),),
    )
    conn.commit()
    install.open()


@pytest.mark.parametrize("how", REPAIRS)
def test_an_old_hidden_row_counts_for_turns_of_other_projects(install, how):  # noqa: F811
    _turns(install, X, project="p1")
    _turns(install, X, project="p2")
    _lose(install, 2)
    _hide(install, 1)
    _forget_id(install, 1)
    out = _repair(install, how)
    assert _state(install) == {None: True, 2: True}
    assert out["added_hidden"] == 1
    assert install.found() == []


def test_a_forced_hide_counts_only_with_the_words_as_they_were_given(install):  # noqa: F811
    _turns(install, "modern art is fun", "a party is fun")
    _lose(install, 2)
    assert len(run(install.vmem().supersede_matching(" art ", agent="a", force=True))) == 1
    install.reconcile(repair=True)
    assert _state(install) == {1: True, 2: False}


def _copied_on_a(install, tmp_path):  # noqa: F811
    """Machine A holds the p2 turn only as a copied hide; B holds it visible."""
    _turns(install, X, project="p1")
    _turns(install, X, project="p2")
    install.close()
    a, b, c = install.path / "vector-memory.db", tmp_path / "b.db", tmp_path / "c.db"
    shutil.copy(a, b)
    shutil.copy(a, c)
    _lose(install, 2)
    return a, b, c


def _valid_to(path, project):
    conn = sqlite3.connect(path)
    try:
        return [r[0] for r in conn.execute(
            "SELECT valid_to FROM vector_memory WHERE json_extract(metadata_json, '$.project') = ?",
            (project,),
        )]
    finally:
        conn.close()


def test_a_hide_by_hand_travels_on_through_a_machine_with_a_copied_one(install, tmp_path):  # noqa: F811
    a, b, c = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    with sqlite3.connect(b) as conn:  # the person hides the p2 turn on B
        conn.execute("UPDATE vector_memory SET valid_to = ? WHERE id = 2", (time.time(),))
    conn.close()
    install.close()
    merge_vectors(str(a), str(b), peer_id="b")
    assert "hidden_with" not in _meta(install, 2)
    reasons = {r["id"]: r["reason"] for r in run(install.vmem().list_hidden("a"))}
    assert reasons[_row(install, 2)] == "sync"
    install.close()
    merge_vectors(str(c), str(a), peer_id="a")
    assert _valid_to(c, "p2") != [None]


def test_a_hide_by_hand_travels_on_with_its_own_time(install, tmp_path):  # noqa: F811
    """C restored the row after the hide that A copied and before the one on B."""
    a, b, c = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    install.close()
    now = time.time()
    with sqlite3.connect(c) as conn:
        conn.execute(
            "INSERT INTO supersede_audit (row_id, at, reason, ref, caller) "
            "VALUES (2, ?, 'restored', '', '')", (now + 100,),
        )
    conn.close()
    with sqlite3.connect(b) as conn:
        conn.execute("UPDATE vector_memory SET valid_to = ? WHERE id = 2", (now + 200,))
    conn.close()
    merge_vectors(str(a), str(b), peer_id="b")
    merge_vectors(str(c), str(a), peer_id="a")
    assert _valid_to(a, "p2") == _valid_to(c, "p2") == [now + 200]


@pytest.mark.parametrize("hidden_again", [True, False])
def test_words_said_again_after_a_copied_hide_reach_a_machine_without_them(
    install, tmp_path, hidden_again  # noqa: F811
):
    """The peer has the copied hide first, then its own row with the same words."""
    _turns(install, X, project="p1")
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    _turns(install, X, project="p2")
    _lose(install, 2)
    _hide(install, 1)
    install.reconcile(repair=True)
    _turns(install, X, project="p2")
    assert _state(install) == {1: True, 2: True, 3: False}
    if hidden_again:
        _hide(install, 3)
    install.close()
    for _ in range(2):  # the second merge changes nothing
        merge_vectors(str(peer), str(here), peer_id="here")
        assert [v is not None for v in _valid_to(peer, "p2")] == [hidden_again]
    shutil.copy(peer, here)
    assert "hidden_with" not in _meta(install, 3)


def test_the_same_words_twice_with_one_hidden_do_not_stop_a_merge(install, tmp_path):  # noqa: F811
    """No copied hide here: both rows are new to the other machine, with one key."""
    _turns(install, "something else")
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    _turns(install, X, X, project="p2")
    _hide(install, 3)
    install.close()
    merge_vectors(str(peer), str(here), peer_id="here")
    assert [v is not None for v in _valid_to(peer, "p2")] == [True]


def test_the_hide_of_the_first_turn_leaves_the_note_of_its_copy(install, tmp_path):  # noqa: F811
    """Both turns have one key for the merge; the peer's hide is the first one's."""
    _turns(install, X, X)
    _lose(install, 2)
    _hide(install, 1)
    install.close()
    here, peer = install.path / "vector-memory.db", tmp_path / "peer.db"
    shutil.copy(here, peer)
    install.reconcile(repair=True)
    note = _meta(install, 2)["hidden_with"]
    install.close()
    merge_vectors(str(here), str(peer), peer_id="peer")
    assert _meta(install, 2)["hidden_with"] == note
    out = run(install.vmem().restore([1]))
    assert out and install.vmem().still_hidden_with([1]) == [_row(install, 2)]


def test_a_merge_keeps_an_added_row_with_its_archived_shelf(install, tmp_path):  # noqa: F811
    a, b, _ = _copied_on_a(install, tmp_path)
    with sqlite3.connect(b) as conn:  # newer there: its metadata replaces ours
        conn.execute("UPDATE vector_memory SET created_at = created_at + 9999 WHERE id = 2")
    conn.close()
    run(admin.shelf_archive("a", expect_empty=False, **install.admin_args()))
    assert install.reconcile(repair=True)["added_hidden"] == 1
    install.close()
    merge_vectors(str(a), str(b), peer_id="b")
    assert _state(install)[2] is True
    run(admin.shelf_unarchive("a", **install.admin_args()))
    assert _state(install)[2] is False


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_visible_old_row_of_another_project_stays_visible(install, by_hand):  # noqa: F811
    """Its project tells whose row it is: not the p1 turn's, which has none."""
    _turns(install, X, project="p1")
    _turns(install, X, project="p1")
    _turns(install, X, project="p2")
    if by_hand:
        _hide(install, 1)
    else:
        assert len(run(install.vmem().supersede_matching(X, agent="a", max_rows=9))) == 3
        run(install.vmem().restore([_row(install, 3)]))
    _lose(install, 2)
    _forget_id(install, 3)
    install.reindex()
    assert _state(install) == {1: True, 2: True, 3: False}


# --- green before and after -------------------------------------------------


@pytest.mark.parametrize("how", REPAIRS)
def test_words_said_again_after_the_hide_come_back(install, how):  # noqa: F811
    _turns(install, X)
    _hide(install, 1)
    _turns(install, X)
    assert _state(install) == {1: True, 2: False}  # a new message stays visible
    _lose(install, 2)
    _repair(install, how)
    assert _state(install) == {1: True, 2: False}


def test_words_said_after_the_hide_stay_visible_beside_an_added_copy(lost):
    """The copy is written now, but its hide is as old as the first one."""
    _turns(lost, X)
    lost.reconcile(repair=True)
    _lose(lost, 3)
    lost.reconcile(repair=True)
    assert _state(lost)[3] is False


@pytest.mark.parametrize("how", REPAIRS)
def test_hidden_rows_of_others_count_for_nobody(install, how):  # noqa: F811
    _turns(install, X)
    _turns(install, X, agent="b")
    _lose(install, 1)
    _hide(install, 2, agent="b")
    row = run(install.vmem().add(X, {}))  # a row without an agent
    assert run(install.vmem().supersede(row))
    _repair(install, how)
    assert _state(install) == {1: False}
    assert _state(install, "b") == {2: True}


@pytest.mark.parametrize("cut_short", [False, True])
def test_a_visible_turn_with_the_words_of_a_hidden_one_survives_a_reindex(install, cut_short):  # noqa: F811
    _turns(install, X, X)
    _hide(install, 1)
    if cut_short:
        _cut_short(install)
    out = install.reindex()
    assert (out["readded"], out["reindexed_ok"]) == (1, True)
    assert _state(install) == {1: True, 2: False}


@pytest.mark.parametrize("same_file", [False, True])
def test_a_changed_file_hides_only_its_own_chunks(install, same_file):  # noqa: F811
    def _chunk(path):
        return {"id": f"{path}-{time.time()}", "text": X,
                "metadata": {"collection_id": "c", "file_path": path, "file_hash": "1"}}

    for path in ("one.md", "one.md" if same_file else "two.md"):
        run(api.ingest_batch([_chunk(path)], agent="a", data_dir=install.data))
    _lose(install, 2)
    assert _supersede_collection_rows(install.vmem(), "c", {"one.md": "2"}) == 1
    install.vmem()._conn.commit()
    install.reconcile(repair=True)
    assert _state(install) == {1: True, 2: same_file}


def test_a_batch_sent_again_on_purpose_is_added_visibly(install):  # noqa: F811
    item = {"id": "i1", "text": X}
    run(api.ingest_batch([item], agent="a", data_dir=install.data))
    _hide(install, 1)
    run(api.ingest_batch([item], agent="a", data_dir=install.data))
    assert _state(install) == {1: True, 2: False}


def test_an_old_visible_row_beside_an_old_hidden_one_of_another_project(install):  # noqa: F811
    _turns(install, X, project="p1")
    _turns(install, X, project="p2")
    _hide(install, 1)
    _forget_id(install, 1)
    _forget_id(install, 2)
    install.reindex()
    assert _state(install) == {None: True, 2: False}


def _p2_rows(store, agent="a"):
    """The rows of the p2 turn: ``[(id, hidden, metadata)]``, one per row."""
    out = []
    for row in store.vmem().rows_of(agent, "TRUE"):
        meta = json.loads(
            store.vmem()._conn.execute(
                "SELECT metadata_json FROM vector_memory WHERE id = ?", (row["id"],)
            ).fetchone()[0]
        )
        if meta.get("project") == "p2":
            out.append((row["id"], row["hidden"], meta))
    return out


def _say_again(peer, project="p2", when=None):
    """Give the peer's visible row of ``project`` a time later than a hide.

    The ``timestamp`` and the ``created_at`` of the p2 row both become ``when``,
    since a row the peer stored at that time says so in both places.
    """
    when = time.time() if when is None else when
    with sqlite3.connect(peer) as conn:
        conn.execute(
            "UPDATE vector_memory SET metadata_json = json_set(metadata_json, '$.timestamp', ?), "
            "created_at = ? WHERE json_extract(metadata_json, '$.project') = ?",
            (when, when, project),
        )


def test_a_visible_peer_row_said_after_a_copied_hide_arrives_visible(
    install, tmp_path,  # noqa: F811
):
    """A: only a copied hide for the p2 turn. B has it visible, said after the hide."""
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    assert _state(install) == {1: True, 2: True}
    _say_again(b)
    install.close()
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["added"] == 1 and out["deduped"] == 1
    # one hidden row (the copied one, untouched) and one visible one beside it
    p2 = _p2_rows(install)
    assert len(p2) == 2
    assert sorted(hidden for _, hidden, _ in p2) == [False, True]
    assert install.found() == [X]
    visible = [meta for _, hidden, meta in p2 if not hidden]
    assert visible[0].get("hidden_with") is None
    # the local copied row stays exactly as it was
    copied = [meta for _, hidden, meta in p2 if hidden][0]
    assert copied["hidden_with"]["row"] == 1
    again = merge_vectors(str(a), str(b), peer_id="b")
    assert again["added"] == 0 and again["deduped"] == 2


@pytest.mark.parametrize("stated, stored", [
    (3600, -100000),
    (3600, 0),
    (3600, float("inf")),
    (-100000, 3600),
])
def test_a_peer_row_needs_both_times_after_a_copied_hide(
    install, tmp_path, stated, stored,  # noqa: F811
):
    """The peer's row only beats a copied hide when both its times say so.

    ``stated`` is the time the peer says the words were said, ``stored`` the
    time the peer stored its row, both as seconds from the hide. A stored time
    that is not a finite number is not told: the row stays hidden.
    """
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    hidden_with = _p2_rows(install)[0][2]["hidden_with"]
    hide_at = hidden_with["at"]
    _say_again(b, when=hide_at + stated)
    with sqlite3.connect(b) as conn:
        conn.execute(
            "UPDATE vector_memory SET created_at = ? "
            "WHERE json_extract(metadata_json, '$.project') = 'p2'",
            (hide_at + stored,),
        )
    conn.close()
    install.close()
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["added"] == 0
    assert [hidden for _, hidden, _ in _p2_rows(install)] == [True]


def test_a_second_merge_of_the_same_two_stores_changes_nothing(
    install, tmp_path,  # noqa: F811
):
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    _say_again(b)
    install.close()
    merge_vectors(str(a), str(b), peer_id="b")
    first = {
        r["id"]: (r["text"], r["metadata_json"], r["valid_to"], r["created_at"])
        for r in install.vmem()._conn.execute("SELECT * FROM vector_memory")
    }
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["added"] == 0
    after = {
        r["id"]: (r["text"], r["metadata_json"], r["valid_to"], r["created_at"])
        for r in install.vmem()._conn.execute("SELECT * FROM vector_memory")
    }
    assert first == after


def test_a_peer_hide_takes_over_a_copied_one_with_an_older_created_at(
    install, tmp_path,  # noqa: F811
):
    """A has the p2 turn as a copied hide. B hides it later but with an older created_at."""
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    install.close()
    now = time.time()
    with sqlite3.connect(b) as conn:  # B hides it later, but its clock is older
        conn.execute("UPDATE vector_memory SET valid_to = ? WHERE id = 2", (now + 200,))
        conn.execute("UPDATE vector_memory SET created_at = created_at - 100000 WHERE id = 2")
    conn.close()
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["metadata_updated"] == 1
    assert _valid_to(a, "p2") == [now + 200]


def test_the_way_back_leaves_the_first_machines_visible_row_visible(
    install, tmp_path,  # noqa: F811
):
    """A merges B's visible, later row in; then B merges A back and keeps its own visible."""
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    _say_again(b)
    install.close()
    merge_vectors(str(a), str(b), peer_id="b")
    assert sorted(hidden for _, hidden, _ in _p2_rows(install)) == [False, True]
    merge_vectors(str(b), str(a), peer_id="a")
    # B's own visible p2 row is still visible: nothing re-hid it
    conn = sqlite3.connect(b)
    try:
        hidden = [
            r[0]
            for r in conn.execute(
                "SELECT valid_to FROM vector_memory "
                "WHERE json_extract(metadata_json, '$.project') = 'p2'"
            )
        ]
    finally:
        conn.close()
    assert hidden == [None]


@pytest.mark.parametrize("stamp", [None, "last week", True])
def test_a_peer_row_without_a_usable_time_stays_hidden_beside_a_copied_hide(
    install, tmp_path, stamp,  # noqa: F811
):
    """No number, a bool or a text: it cannot be told when the words were said."""
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    with sqlite3.connect(b) as conn:
        if stamp is None:
            conn.execute(
                "UPDATE vector_memory SET metadata_json = json_remove(metadata_json, '$.timestamp') "
                "WHERE json_extract(metadata_json, '$.project') = 'p2'"
            )
        else:
            conn.execute(
                "UPDATE vector_memory SET metadata_json = json_set(metadata_json, '$.timestamp', ?) "
                "WHERE json_extract(metadata_json, '$.project') = 'p2'",
                (stamp,),
            )
    conn.close()
    install.close()
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["added"] == 0
    assert [hidden for _, hidden, _ in _p2_rows(install)] == [True]


def test_a_peers_own_later_hide_still_takes_over_a_copied_one(
    install, tmp_path,  # noqa: F811
):
    """The peer hides it after the copied hide, with a newer time: it wins."""
    a, b, _ = _copied_on_a(install, tmp_path)
    _hide(install, 1)
    install.reconcile(repair=True)
    install.close()
    now = time.time()
    with sqlite3.connect(b) as conn:  # B hides it later, and its clock is newer
        conn.execute("UPDATE vector_memory SET valid_to = ? WHERE id = 2", (now + 200,))
        conn.execute("UPDATE vector_memory SET created_at = created_at + 100000 WHERE id = 2")
    conn.close()
    out = merge_vectors(str(a), str(b), peer_id="b")
    assert out["metadata_updated"] == 1
    assert _valid_to(a, "p2") == [now + 200]


def test_a_turn_archived_while_a_reindex_was_stopped_is_added_hidden(lost):
    """A: a reindex was interrupted, then turn 4 is archived with no row while
    its words are hidden. The next reindex must add it hidden."""
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)  # turn 3
    _cut_short(lost)
    lost.reconcile(repair=True)  # brings turn 3 back; "unfinished" stays True
    _turns(lost, Y)
    _lose(lost, 4)  # turn 4, archived without a row
    _hide(lost, 3)
    lost.reindex()
    assert _state(lost) == {1: True, 2: True, 3: True, 4: True}
    assert _meta(lost, 4).get("hidden_with") is not None
    assert lost.found() == []


def test_a_turn_archived_twice_between_stops_still_survives_the_last_reindex(lost):
    """A, with two interruptions after the turn was archived."""
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)
    _cut_short(lost)
    lost.reconcile(repair=True)
    _turns(lost, Y)
    _lose(lost, 4)
    _hide(lost, 3)
    _cut_short(lost)  # another interruption, after the turn was archived
    lost.reconcile(repair=True)  # leaves turn 4 alone
    lost.reindex()
    assert _state(lost) == {1: True, 2: True, 3: True, 4: True}
    assert _meta(lost, 4).get("hidden_with") is not None
    assert lost.found() == []


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("own_row", [False, True])
def test_a_turn_archived_between_the_two_reads_of_one_run(lost, monkeypatch, own_row, cut):
    """B: turn 4 is archived after the first read of the archive and before the
    clear, and the words of turn 3 are hidden then. Without a row of its own it is
    added hidden. With one it stays visible, also when that run is cut short."""
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)
    real_begin = vector_memory.VectorMemory.begin_reindex
    done = []

    async def _begin(self, agent, turns=()):
        if not done:
            done.append(True)
            await api.ingest(Y, agent="a", data_dir=lost.data)
            rows = self.archived_rows("a")
            if not own_row:
                self._conn.execute("DELETE FROM vector_memory WHERE id = ?", (rows[4],))
                self._conn.commit()
            assert await self.supersede(rows[3], agent="a")
            if cut:
                await real_begin(self, agent, turns)
                raise RuntimeError("cut short")
        return await real_begin(self, agent, turns)

    monkeypatch.setattr(vector_memory.VectorMemory, "begin_reindex", _begin)
    if cut:
        with pytest.raises(RuntimeError, match="cut short"):
            lost.reindex()
        lost.open()
    out = lost.reindex()
    assert done
    assert _state(lost) == {1: True, 2: True, 3: True, 4: not own_row}
    assert out["reindexed_ok"]


@pytest.mark.parametrize("cut_again", [False, True])
def test_a_turn_with_its_own_row_archived_between_two_runs_stays_visible(lost, cut_again):
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)
    _cut_short(lost)
    lost.reconcile(repair=True)
    _turns(lost, Y)
    _hide(lost, 3)
    if cut_again:
        _cut_short(lost)
    lost.reindex()
    assert _state(lost) == {1: True, 2: True, 3: True, 4: False}


def test_a_turn_that_got_its_row_back_between_two_runs_stays_visible(lost):
    """Turn 4 had no row at the first clear, but had one at the second."""
    Y = "the ferry left at six in the morning"
    _turns(lost, Y, Y)
    _lose(lost, 4)
    _cut_short(lost)
    lost.reconcile(repair=True)
    assert _state(lost) == {1: True, 3: False, 4: False}
    _hide(lost, 3)
    _cut_short(lost)
    lost.reindex()
    assert _state(lost) == {1: True, 2: True, 3: True, 4: False}


def test_words_said_again_after_the_hide_between_two_runs_stay_visible(lost):
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)
    _cut_short(lost)
    lost.reconcile(repair=True)
    _hide(lost, 3)
    _turns(lost, Y)
    _lose(lost, 4)
    lost.reindex()
    assert _state(lost) == {1: True, 2: True, 3: True, 4: False}


def test_a_note_that_is_a_plain_list_counts_for_its_ids_alone(lost):
    """As a build between two releases wrote it."""
    Y = "the ferry left at six in the morning"
    _turns(lost, Y)
    _cut_short(lost)
    conn = lost.vmem()._conn
    assert conn.execute(
        "UPDATE store_meta SET value = '[2]' WHERE key = 'reindex_missing:a'"
    ).rowcount == 1
    conn.commit()
    lost.open()
    lost.reconcile(repair=True)
    _turns(lost, Y)
    _lose(lost, 4)
    _hide(lost, 3)
    assert lost.reindex()["reindexed_ok"]
    assert _state(lost) == {1: True, 2: True, 3: True, 4: False}


def test_outside_an_unfinished_rebuild_no_turn_counts_as_missing(install):  # noqa: F811
    """Another process may finish the rebuild just before this one asks."""
    _turns(install, X, "other words")
    assert install.reindex()["reindexed_ok"]
    without_row = install.vmem().turns_without_row("a")
    assert [i for i in (1, 2, 3) if i in without_row] == []


def test_a_retry_does_not_report_a_row_another_process_added_hidden(
    install, monkeypatch, other,  # noqa: F811
):
    """The reply names the row it wrote, not a hidden twin another process added."""
    item = {"role": "user", "content": X, "source_id": "retry-1"}
    _turns(install, item)
    _lose(install, 1)
    second = other()

    real_add = install.vmem().add
    span = 1

    async def _add(text, *args, **kwargs):
        second._conn.execute(
            "INSERT INTO vector_memory "
            "(text, embedding, metadata_json, created_at, valid_to) "
            "VALUES (?, ?, ?, ?, ?)",
            (text, b"\x00" * 4, json.dumps({"agent": "a", "archive_span_id": span}),
             0.0, time.time()),
        )
        second._conn.commit()
        return await real_add(text, *args, **kwargs)

    monkeypatch.setattr(install.vmem(), "add", _add)
    out = install.ingest(item)
    assert out["duplicate"] is True
    assert out["vector_id"] is None
    assert "degraded" not in out
    assert "vector_failures" not in out
    assert out["vector_id"] != second._conn.execute(
        "SELECT id FROM vector_memory WHERE valid_to IS NOT NULL"
    ).fetchone()[0]
    assert _state(install) == {1: True}


def test_a_retry_during_an_unfinished_reindex_is_no_failed_vector(install):  # noqa: F811
    """The turn is left for the reindex on purpose, so nothing failed."""
    item = {"role": "user", "content": X, "source_id": "s2"}
    _turns(install, X, item)
    _hide(install, 1)
    _cut_short(install)
    out = install.ingest(item)
    assert (out["duplicate"], out["vector_id"]) == (True, None)
    assert "degraded" not in out
    assert _state(install) == {1: True}


def test_a_shelf_open_again_writes_against_a_row_hidden_while_it_reads(
    install, monkeypatch, other,  # noqa: F811
):
    """No other process can hide a row between the shelf's read and its writes."""
    _turns(install, X)  # the turn the shelf archives
    _turns(install, "another turn", agent="b")  # not the shelf's, hidden after its read
    run(admin.shelf_archive("a", expect_empty=False, **install.admin_args()))
    vmem = install.vmem()
    second = other()
    second._conn.execute("PRAGMA busy_timeout=0")
    hidden = {"happened": False}

    class _Conn:
        """Passes everything on; intercepts the shelf's read of hidden rows."""

        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def execute(self, sql, *params):
            if "SELECT id, metadata_json FROM vector_memory WHERE valid_to IS NOT NULL" in sql:
                # The shelf reads its hidden rows. Right after that read -- and
                # before it uses the rows -- the other connection hides the
                # second turn, as the shelf would. With the fix the shelf holds
                # the write lock, so this is refused; without it the shelf
                # already read the rows and the turn comes back hidden.
                cur = self._conn.execute(sql, *params)

                class _Cursor:
                    def __getattr__(self, name):
                        return getattr(cur, name)

                    def fetchall(self):
                        if not hidden["happened"]:
                            hidden["happened"] = True
                            with pytest.raises(sqlite3.OperationalError):
                                second._conn.execute(
                                    "UPDATE vector_memory SET valid_to = ?, "
                                    "metadata_json = json_set(metadata_json, "
                                    "'$.hidden_by', 'shelf-archive:0') "
                                    "WHERE text = ?",
                                    (time.time(), "another turn"),
                                )
                        return cur.fetchall()

                return _Cursor()
            return self._conn.execute(sql, *params)

    monkeypatch.setattr(vmem, "_conn", _Conn(vmem._conn))
    out = run(admin.shelf_unarchive("a", **install.admin_args()))
    assert out["rows_restored"] == 1  # the turn the shelf had archived
    assert _state(install) == {1: False}  # the shelf turn is back
    assert _state(install, "b") == {2: False}  # the turn hidden mid-read is back


def test_a_shelf_open_again_without_hidden_rows_leaves_no_transaction(
    install, other,  # noqa: F811
):
    """A shelf unarchive that restores nothing leaves no open transaction."""
    _turns(install, X, "another turn")
    run(admin.shelf_archive("a", expect_empty=False, **install.admin_args()))
    run(admin.shelf_unarchive("a", **install.admin_args()))  # both come back
    assert not install.vmem()._conn.in_transaction
    vmem = install.vmem()
    second = other()
    second._conn.execute("PRAGMA busy_timeout=0")
    out = run(admin.shelf_unarchive("a", **install.admin_args()))
    assert out["rows_restored"] == 0
    assert not vmem._conn.in_transaction
    # A second connection can write right afterwards, so nothing is held open.
    second._conn.execute("UPDATE vector_memory SET valid_to = valid_to WHERE id = 1")
    second._conn.commit()
    assert _state(install) == {1: False, 2: False}
