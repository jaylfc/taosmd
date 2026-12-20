"""Sealed records keep their ids, and still open, after a restore to another path."""

from __future__ import annotations

import json
import shutil
import sqlite3

import pytest

from taosmd import keywrap
from taosmd.archive import ArchiveStore
from tests._seal_support import TOKEN


@pytest.fixture(autouse=True)
def _clean_state():
    keywrap._reset_process_state()
    yield
    keywrap._reset_process_state()


async def _open(root):
    store = ArchiveStore(archive_dir=root / "archive", index_path=root / "archive-index.db")
    await store.init()
    return store


def _raw(root):
    return [json.loads(x) for p in sorted((root / "archive").rglob("*.jsonl")) for x in p.read_text().splitlines()]


@pytest.mark.asyncio
@pytest.mark.parametrize("sealed", [True, False])
async def test_sealed_rows_match_their_lines_after_a_move(tmp_path, monkeypatch, sealed):
    root, new = tmp_path / "old", tmp_path / "elsewhere"
    store = await _open(root)
    if not sealed:
        monkeypatch.setattr(store, "_seal_prepare", lambda hits: None)
    data = [
        {"content": f"key {TOKEN} end", "nested": [{"note": f"again {TOKEN}"}], "n": 1},
        {"content": "plain"},
        {"content": f"two {TOKEN} and {TOKEN}"},
    ]
    ids = [await store.record("conversation", d, summary=d["content"], agent_name="a") for d in data]
    await store.close()
    raw = _raw(root)
    assert ("seal" in raw[0]) is sealed
    assert TOKEN not in json.dumps(raw)

    shutil.move(str(root), str(new))
    conn = sqlite3.connect(new / "archive-index.db")
    conn.execute("UPDATE archive_index SET line_number = 4 - line_number")  # rows on the wrong lines
    conn.commit()
    conn.close()

    store = await _open(new)
    try:
        # Every row finds its own record by content, without help from the seq.
        rows = store._conn.execute("SELECT * FROM archive_index").fetchall()
        lines = [json.dumps(r) for r in raw]
        assert {i: ln for i, (ln, _) in store._place_rows(rows, lines).items()} == dict(zip(ids, (1, 2, 3)))
        await store.rebuild()
        got = {r["id"]: r["line_number"] for r in store._conn.execute("SELECT id, line_number FROM archive_index")}
        assert got == dict(zip(ids, (1, 2, 3)))
        assert _raw(new) == raw, "raw lines are never rewritten"
        assert TOKEN not in "".join(store._conn.iterdump())
        if sealed:
            opened = await store.reveal(raw[0])
            assert opened["data"] == data[0] and opened["summary"] == data[0]["content"]
    finally:
        await store.close()
