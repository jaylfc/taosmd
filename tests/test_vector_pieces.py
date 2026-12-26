"""Tests for long_text_pieces side-table storage (no search/read path)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sqlite3

from taosmd.text_pieces import later_pieces
from taosmd.vector_memory import VectorMemory


def run(coro):
    return asyncio.run(coro)


def _make_store(tmp_path, *, name="vec.db", long_text_pieces=False, binary_quant=False):
    vmem = VectorMemory(
        db_path=str(tmp_path / name),
        embed_mode="onnx",
        long_text_pieces=long_text_pieces,
        binary_quant=binary_quant,
    )
    return vmem


def _patch_embedder(vmem, *, seen=None, fail_on=None):
    seen = seen if seen is not None else []

    async def _fake_embed(text: str, task: str = "search_document"):
        seen.append({"text": text, "task": task})
        if fail_on is not None and fail_on(text):
            return []
        # 8-dim deterministic vector from text content/length.
        base = float((sum(text.encode("utf-8")) % 255) + 1)
        return [base + i for i in range(8)]

    vmem.embed = _fake_embed  # type: ignore[assignment]
    return seen


def _open_raw(db_path):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def _table_names(db_path):
    con = _open_raw(db_path)
    try:
        return {
            r["name"]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        con.close()


def _trigger_names(db_path):
    con = _open_raw(db_path)
    try:
        return {
            r["name"]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='trigger'")
        }
    finally:
        con.close()


def _piece_rows(db_path):
    con = _open_raw(db_path)
    try:
        return [dict(r) for r in con.execute(
            "SELECT row_id, start_at, end_at, embedding FROM vector_pieces ORDER BY row_id, start_at"
        )]
    finally:
        con.close()


def _vector_rows(db_path):
    con = _open_raw(db_path)
    try:
        return [dict(r) for r in con.execute(
            "SELECT id, text, embedding, metadata_json, valid_to FROM vector_memory ORDER BY id"
        )]
    finally:
        con.close()


def _decode_len(raw, *, binary_quant):
    if binary_quant:
        return len(base64.b64decode(raw))
    if raw.lstrip().startswith("["):
        return len(json.loads(raw))
    return len(base64.b64decode(raw)) // 4


def test_off_no_table_no_trigger_and_rows_same_as_before(tmp_path):
    text = "x" * 2000
    off = _make_store(tmp_path, name="off.db", long_text_pieces=False)
    run(off.init())
    seen = _patch_embedder(off)
    row_id = run(off.add(text, {"agent": "a"}))
    run(off.close())

    assert row_id > 0
    assert "vector_pieces" not in _table_names(tmp_path / "off.db")
    assert _trigger_names(tmp_path / "off.db").isdisjoint(
        {"vector_pieces_delete", "vector_pieces_embedding_update"}
    )
    rows = _vector_rows(tmp_path / "off.db")
    assert len(rows) == 1
    assert rows[0]["text"] == text
    # Only the main row embedding was computed.
    assert len(seen) == 1
    assert seen[0]["task"] == "search_document"
    assert seen[0]["text"] == text


def test_on_long_message_stores_pieces_with_offsets_short_none(tmp_path):
    long_text = ("sentence one. " + ("alpha beta gamma delta. " * 120)).strip()
    assert len(long_text) > 512
    short_text = "short message"

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(long_text, {"agent": "a"}))
    short_id = run(vmem.add(short_text, {"agent": "a"}))
    run(vmem.close())

    rows = _vector_rows(tmp_path / "vec.db")
    assert [r["id"] for r in rows] == [long_id, short_id]

    pieces = _piece_rows(tmp_path / "vec.db")
    expected = later_pieces(long_text)
    assert len(expected) > 0
    assert [(p["row_id"], p["start_at"], p["end_at"]) for p in pieces] == [
        (long_id, s, e) for s, e in expected
    ]
    assert all(p["embedding"] for p in pieces)
    assert all(p["row_id"] != short_id for p in pieces)


def test_secret_after_first_chunk_not_sent_to_embedder(tmp_path):
    secret = "sk-SECRET1234567890"
    text = "A" * 900 + secret + "B" * 900
    assert len(text) > 512

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    seen = _patch_embedder(vmem)
    row_id = run(vmem.add(text, {"agent": "a"}))
    run(vmem.close())

    assert row_id > 0
    assert seen  # row + pieces
    assert all(secret not in call["text"] for call in seen)
    # The redacted main row was stored.
    stored = _vector_rows(tmp_path / "vec.db")[0]["text"]
    assert secret not in stored
    assert "[REDACTED" in stored


def test_failing_piece_stores_row_without_pieces_and_warns(tmp_path, caplog):
    text = ("prefix. " + ("middle content. " * 140)).strip()
    spans = later_pieces(text)
    assert len(spans) >= 2
    bad_start, bad_end = spans[1]

    def fail_on(chunk):
        return chunk == text[bad_start:bad_end]

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem, fail_on=fail_on)
    with caplog.at_level(logging.WARNING):
        row_id = run(vmem.add(text, {"agent": "a"}))
    run(vmem.close())

    assert row_id > 0
    assert len(_vector_rows(tmp_path / "vec.db")) == 1
    assert _piece_rows(tmp_path / "vec.db") == []
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(str(len(spans)) in msg and "without pieces" in msg for msg in warnings)
    assert all(text[:80] not in msg for msg in warnings)


def test_clear_one_agent_removes_its_pieces_only(tmp_path):
    text_a = ("agent a. " + ("lorem ipsum dolor sit amet. " * 120)).strip()
    text_b = ("agent b. " + ("other content goes here. " * 120)).strip()

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add(text_a, {"agent": "a"}))
    row_b = run(vmem.add(text_b, {"agent": "b"}))
    deleted = run(vmem.clear(agent="a"))
    run(vmem.close())

    assert deleted == 1
    rows = _vector_rows(tmp_path / "vec.db")
    assert [r["id"] for r in rows] == [row_b]
    pieces = _piece_rows(tmp_path / "vec.db")
    assert pieces
    assert {p["row_id"] for p in pieces} == {row_b}


def test_supersede_and_restore_leave_pieces(tmp_path):
    text = ("kept. " + ("important tail detail. " * 140)).strip()
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    row_id = run(vmem.add(text, {"agent": "a"}))
    before = _piece_rows(tmp_path / "vec.db")
    assert before

    assert run(vmem.supersede(row_id, agent="a")) is True
    assert _piece_rows(tmp_path / "vec.db") == before

    assert run(vmem.restore([row_id])) == [row_id]
    assert _piece_rows(tmp_path / "vec.db") == before
    run(vmem.close())


def test_reindex_rebuilds_pieces_for_kept_and_visible_rows(tmp_path):
    visible_text = ("visible. " + ("visible tail token. " * 140)).strip()
    hidden_text = ("hidden. " + ("hidden tail token. " * 140)).strip()
    missing_text = ("missing. " + ("missing tail token. " * 140)).strip()

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    visible_id = run(vmem.add(visible_text, {"agent": "a", "archive_span_id": 1}))
    hidden_id = run(vmem.add(hidden_text, {"agent": "a", "archive_span_id": 2}))
    missing_id = run(vmem.add(missing_text, {"agent": "a", "archive_span_id": 3}))
    assert run(vmem.supersede(hidden_id, agent="a")) is True

    # Leave stale pieces behind to prove reindex replaces them.
    con = _open_raw(tmp_path / "vec.db")
    try:
        con.execute(
            "INSERT INTO vector_pieces (row_id, start_at, end_at, embedding) VALUES (?, ?, ?, ?)",
            (visible_id, 999999, 1000000, "stale"),
        )
        con.execute("DELETE FROM vector_memory WHERE id = ?", (missing_id,))
        con.commit()
    finally:
        con.close()

    kept, cleared, _attempt = run(vmem.begin_reindex("a"))
    kept_ids = {r["id"] for r in kept}
    assert hidden_id in kept_ids
    # visible row was cleared (not kept) and will be re-added by caller path;
    # missing row was already deleted.
    assert visible_id not in kept_ids
    assert cleared >= 1

    # Simulate caller re-adding the cleared visible row.
    new_visible_id = run(vmem.add(visible_text, {"agent": "a", "archive_span_id": 1}))
    run(vmem.close())

    pieces = _piece_rows(tmp_path / "vec.db")
    rows = _vector_rows(tmp_path / "vec.db")
    row_ids = {r["id"] for r in rows}
    assert hidden_id in row_ids
    assert new_visible_id in row_ids
    assert missing_id not in row_ids

    piece_row_ids = {p["row_id"] for p in pieces}
    assert hidden_id in piece_row_ids
    assert new_visible_id in piece_row_ids
    assert missing_id not in piece_row_ids
    assert not any(p["embedding"] == "stale" for p in pieces)

    hidden_pieces = [p for p in pieces if p["row_id"] == hidden_id]
    assert [(p["start_at"], p["end_at"]) for p in hidden_pieces] == later_pieces(hidden_text)


def test_plain_sqlite_delete_and_embedding_update_remove_pieces(tmp_path):
    text = ("plain. " + ("raw sqlite changes. " * 140)).strip()
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    row1 = run(vmem.add(text, {"agent": "a"}))
    row2 = run(vmem.add(text + " second", {"agent": "a"}))
    run(vmem.close())

    assert {p["row_id"] for p in _piece_rows(tmp_path / "vec.db")} == {row1, row2}

    con = _open_raw(tmp_path / "vec.db")
    try:
        con.execute("UPDATE vector_memory SET embedding = ? WHERE id = ?", ("changed", row1))
        con.execute("DELETE FROM vector_memory WHERE id = ?", (row2,))
        con.commit()
    finally:
        con.close()

    pieces = _piece_rows(tmp_path / "vec.db")
    assert pieces == []


def test_binary_quant_pieces_packed_like_rows(tmp_path):
    text = ("quant. " + ("packed payload. " * 140)).strip()
    vmem = _make_store(tmp_path, long_text_pieces=True, binary_quant=True)
    run(vmem.init())
    _patch_embedder(vmem)
    row_id = run(vmem.add(text, {"agent": "a"}))
    run(vmem.close())

    rows = _vector_rows(tmp_path / "vec.db")
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == row_id
    row_len = _decode_len(row["embedding"], binary_quant=True)
    assert row_len == 1  # 8 dims packed into 1 byte

    pieces = _piece_rows(tmp_path / "vec.db")
    assert pieces
    for piece in pieces:
        assert _decode_len(piece["embedding"], binary_quant=True) == row_len
        # valid base64 and not JSON
        raw = base64.b64decode(piece["embedding"], validate=True)
        assert isinstance(raw, (bytes, bytearray))
        assert not piece["embedding"].lstrip().startswith("[")
