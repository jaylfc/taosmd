"""Tests for long_text_pieces search (P1c): search uses the stored pieces."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from taosmd.vector_memory import VectorMemory


def run(coro):
    return asyncio.run(coro)


def _long_text(match_at: int = 2500, total: int = 3000) -> str:
    mid = "MATCHME in the tail sentence here. "
    assert match_at + len(mid) <= total
    return "x" * match_at + mid + "y" * (total - match_at - len(mid))


def _make_store(tmp_path, *, name="vec.db", long_text_pieces=False, binary_quant=False):
    vmem = VectorMemory(
        db_path=str(tmp_path / name),
        embed_mode="onnx",
        long_text_pieces=long_text_pieces,
        binary_quant=binary_quant,
    )
    return vmem


def _patch_embedder(vmem, *, seen=None):
    seen = seen if seen is not None else []

    async def _fake_embed(text: str, task: str = "search_document"):
        seen.append({"text": text, "task": task})
        # The query itself.
        if text == "MATCHME":
            return [-1.0, 9.0, 0.0] + [0.0] * 5
        # A short message whose whole text is the match (row wins, no pieces).
        if text == "MATCHME in a haystack":
            return [1.0, 4.0, 5.0] + [0.0] * 5
        # Any other short text containing the term: a piece, scores best.
        if "MATCHME" in text and len(text) <= 512:
            return [-1.0, 9.0, 0.0] + [0.0] * 5
        # A long text containing the term: diluted row, scores weakly.
        if "MATCHME" in text:
            return [9.0, 0.0, 0.0] + [0.0] * 5
        # Weak baseline.
        return [9.0, 0.0, 0.0] + [0.0] * 5

    vmem.embed = _fake_embed  # type: ignore[assignment]
    return seen


def _ids(results):
    return [r["id"] for r in results]


# -- RED-FIRST: long message matched only by its tail piece ---------------


def test_long_message_match_past_start_top_only_with_pieces(tmp_path):
    long_text = _long_text(2500, 3000)
    short_text = "MATCHME in a haystack"
    filler = "nothing of interest here at all"

    off = _make_store(tmp_path, name="off.db", long_text_pieces=False)
    run(off.init())
    _patch_embedder(off)
    long_id = run(off.add(long_text, {"agent": "a"}))
    short_id = run(off.add(short_text, {"agent": "a"}))
    run(off.add(filler, {"agent": "a"}))
    res_off = run(off.search("MATCHME", hybrid=False, limit=5))
    run(off.close())
    assert _ids(res_off)[0] == short_id
    assert _ids(res_off)[0] != long_id
    assert all("matched_span" not in r for r in res_off)

    on = _make_store(tmp_path, name="on.db", long_text_pieces=True)
    run(on.init())
    _patch_embedder(on)
    run(on.add(long_text, {"agent": "a"}))
    run(on.add(short_text, {"agent": "a"}))
    run(on.add(filler, {"agent": "a"}))
    res_on = run(on.search("MATCHME", hybrid=False, limit=5))
    run(on.close())
    assert _ids(res_on)[0] == long_id
    hit = res_on[0]
    assert "matched_span" in hit
    start, end = hit["matched_span"]
    assert start <= 2500 < end
    assert "MATCHME" in long_text[start:end]


def test_five_matching_pieces_returned_once(tmp_path):
    text = ("x" * 900 + "MATCHME one. " + "x" * 200 + "MATCHME two. "
            + "x" * 200 + "MATCHME three. " + "x" * 200 + "MATCHME four. "
            + "x" * 200 + "MATCHME five. " + "x" * 300)
    assert len(text) > 512
    assert text.count("MATCHME") == 5
    # Every occurrence sits past the first chunk, so each is covered by a piece.
    assert all(idx >= 512 for idx in _match_indexes(text))

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(text, {"agent": "a"}))
    run(vmem.add("filler", {"agent": "a"}))
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())

    assert _ids(res).count(long_id) == 1
    assert res[0]["id"] == long_id
    assert "matched_span" in res[0]


def _match_indexes(text: str) -> list[int]:
    indexes = []
    start = 0
    while True:
        idx = text.find("MATCHME", start)
        if idx < 0:
            return indexes
        indexes.append(idx)
        start = idx + 1


# -- Scoping: pieces of out-of-scope messages are never scored/returned ---


def test_pieces_respect_active_row_scope(tmp_path):
    now = time.time()
    long_text = _long_text(2500, 3000)

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    visible_id = run(vmem.add(long_text, {"agent": "a", "project": "p"}))
    hidden_id = run(vmem.add(long_text, {"agent": "a", "project": "p"}))
    other_agent_id = run(vmem.add(long_text, {"agent": "b", "project": "p"}))
    other_project_id = run(vmem.add(long_text, {"agent": "a", "project": "other"}))
    forgotten_id = run(
        vmem.add(long_text, {"agent": "a", "project": "p", "forget_after": now - 100})
    )
    assert run(vmem.supersede(hidden_id, agent="a")) is True
    run(vmem.close())

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    res = run(
        vmem.search(
            "MATCHME",
            hybrid=False,
            limit=10,
            project="p",
            search_agents=["a"],
        )
    )
    run(vmem.close())
    ids = _ids(res)
    assert visible_id in ids
    assert hidden_id not in ids
    assert other_agent_id not in ids
    assert other_project_id not in ids
    assert forgotten_id not in ids


# -- matched_span presence ------------------------------------------------


def test_matched_span_for_piece_hit_absent_for_row_hit(tmp_path):
    long_text = _long_text(2500, 3000)
    short_text = "MATCHME at the start"

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(long_text, {"agent": "a"}))
    short_id = run(vmem.add(short_text, {"agent": "a"}))
    run(vmem.close())

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add(long_text, {"agent": "a"}))
    run(vmem.add(short_text, {"agent": "a"}))
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())

    piece_hit = next(r for r in res if r["id"] == long_id)
    assert "matched_span" in piece_hit
    start, end = piece_hit["matched_span"]
    assert start <= 2500 < end
    assert "MATCHME" in long_text[start:end]

    row_hit = next(r for r in res if r["id"] == short_id)
    assert "matched_span" not in row_hit


# -- The reranker is fed the matching part, not text[:512] ----------------


def test_reranker_gets_the_matching_part(tmp_path):
    from taosmd.cross_encoder import CrossEncoderReranker

    long_text = _long_text(2500, 3000)
    mid = "MATCHME in the tail sentence here. "
    assert long_text[2500:2500 + len(mid)] == mid

    recorded = {"texts": []}

    class FakeTokenizer:
        def __call__(self, queries, texts, **kwargs):
            recorded["texts"].extend(list(texts))
            n = len(texts)
            ones = np.ones((n, 4), dtype=np.int64)
            return {
                "input_ids": ones.copy(),
                "attention_mask": ones.copy(),
                "token_type_ids": ones.copy(),
            }

    class FakeSession:
        def get_inputs(self):
            return [
                type("Input", (), {"name": name})()
                for name in ("input_ids", "attention_mask", "token_type_ids")
            ]

        def run(self, *args, **kwargs):
            return [np.array([[0.0], [1.0]], dtype=np.float32)]

    reranker = CrossEncoderReranker(onnx_path="/nonexistent/path")
    reranker._model_file = "dummy.onnx"
    reranker._session = FakeSession()
    reranker._tokenizer = FakeTokenizer()
    reranker._tokenize_lock = None

    results = [
        {"text": long_text, "metadata": {"matched_span": [2500, 2500 + len(mid)]}},
        {"text": "MATCHME at the start", "metadata": {}},
    ]
    scores = reranker._score("MATCHME", results)
    assert recorded["texts"][0] == mid
    assert recorded["texts"][1] == "MATCHME at the start"
    assert scores == [0.0, 1.0]


def test_piece_hit_matched_span_reaches_reranker(tmp_path):
    long_text = _long_text(2500, 3000)

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(long_text, {"agent": "a"}))
    run(vmem.add("filler", {"agent": "a"}))
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())

    piece_hit = next(r for r in res if r["id"] == long_id)
    start, end = piece_hit["matched_span"]
    assert "MATCHME" in long_text[start:end]

    # retrieval._adapt_vector nests the whole vector result under "metadata",
    # so matched_span must be readable from metadata by the reranker.
    adapted = {"text": piece_hit["text"], "metadata": dict(piece_hit)}

    class _RecordingTokenizer:
        def __init__(self) -> None:
            self.texts: list[str] = []

        def __call__(self, queries, texts, **kwargs):
            self.texts.extend(list(texts))
            n = len(texts)
            ones = np.ones((n, 4), dtype=np.int64)
            return {
                "input_ids": ones.copy(),
                "attention_mask": ones.copy(),
                "token_type_ids": ones.copy(),
            }

    class _FakeSession:
        def get_inputs(self):
            return [
                type("Input", (), {"name": name})()
                for name in ("input_ids", "attention_mask", "token_type_ids")
            ]

        def run(self, *args, **kwargs):
            feed = args[1] if len(args) > 1 else {}
            batch = len(next(iter(feed.values()))) if feed else 1
            return [np.array([[float(i)] for i in range(batch)], dtype=np.float32)]

    from taosmd.cross_encoder import CrossEncoderReranker

    reranker = CrossEncoderReranker(onnx_path="/nonexistent/path")
    reranker._model_file = "dummy.onnx"
    recorded = _RecordingTokenizer()
    reranker._session = _FakeSession()
    reranker._tokenizer = recorded
    reranker._tokenize_lock = None
    reranker._score("MATCHME", [adapted])
    assert recorded.texts[0] == long_text[start:end]


def test_missing_pieces_table_is_tolerated(tmp_path):
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(_long_text(2500, 3000), {"agent": "a"}))
    run(vmem.add("filler", {"agent": "a"}))
    vmem._conn.execute("DROP TABLE vector_pieces")
    vmem._conn.commit()
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())
    ids = _ids(res)
    assert long_id in ids
    assert all("matched_span" not in r for r in res)


# -- binary_quant: same winner --------------------------------------------


def test_binary_quant_same_winner(tmp_path):
    long_text = _long_text(2500, 3000)
    short_text = "MATCHME in a haystack"

    vmem = _make_store(tmp_path, long_text_pieces=True, binary_quant=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(long_text, {"agent": "a"}))
    short_id = run(vmem.add(short_text, {"agent": "a"}))
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())
    assert _ids(res)[0] == long_id
    assert "matched_span" in res[0]
    assert _ids(res).index(short_id) > _ids(res).index(long_id)


# -- Some messages with pieces, some without ------------------------------


def test_mixed_pieces_no_bad_rows(tmp_path, caplog):
    import logging

    long_text = _long_text(2500, 3000)
    short_text = "MATCHME here"

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    lid = run(vmem.add(long_text, {"agent": "a"}))
    sid = run(vmem.add(short_text, {"agent": "a"}))
    with caplog.at_level(logging.WARNING):
        res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())

    assert set(_ids(res)) == {lid, sid}
    assert vmem.skipped_rows == {}
    warnings = [str(r.message) for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("piece" in w.lower() and "bad" in w.lower() for w in warnings)


# -- Reopen: off, then on, then off again ---------------------------------


def test_reopen_off_on_off_add_search_clear(tmp_path):
    path = tmp_path / "vec.db"

    vmem = _make_store(path, long_text_pieces=False)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add("hello world", {"agent": "a"}))
    assert run(vmem.search("hello", hybrid=False, limit=5))
    assert run(vmem.clear(agent="a")) >= 0
    run(vmem.close())

    vmem = _make_store(path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add("hello world again", {"agent": "a"}))
    assert run(vmem.search("hello", hybrid=False, limit=5))
    assert run(vmem.clear(agent="a")) >= 0
    run(vmem.close())

    vmem = _make_store(path, long_text_pieces=False)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add("hello world once more", {"agent": "a"}))
    assert run(vmem.search("hello", hybrid=False, limit=5))
    assert run(vmem.clear(agent="a")) >= 0
    run(vmem.close())


# -- off: results equal those before the change ---------------------------


def test_off_results_equal_before(tmp_path):
    long_text = _long_text(2500, 3000)
    short_text = "MATCHME in a haystack"

    vmem = _make_store(tmp_path, long_text_pieces=False)
    run(vmem.init())
    _patch_embedder(vmem)
    run(vmem.add(long_text, {"agent": "a"}))
    sid = run(vmem.add(short_text, {"agent": "a"}))
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())

    assert _ids(res)[0] == sid
    assert all("matched_span" not in r for r in res)


# -- 501 messages with pieces: exactly one pieces query -------------------


def test_501_messages_one_pieces_query(tmp_path):
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    for i in range(501):
        run(vmem.add(_long_text(1000 + i % 400, 1500), {"agent": "a"}))
    run(vmem.close())

    statements = []

    def tracer(stmt):
        if "vector_pieces" in stmt:
            statements.append(stmt)

    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    vmem._conn.set_trace_callback(tracer)  # noqa: SLF001
    try:
        run(vmem.search("MATCHME", hybrid=False, limit=5))
    finally:
        vmem._conn.set_trace_callback(None)  # noqa: SLF001
        run(vmem.close())

    assert len(statements) == 1, statements


# -- Pieces that cannot be used, and equal scoring ------------------------


def _spoil_piece(vmem, value):
    with vmem._conn:
        vmem._conn.execute("UPDATE vector_pieces SET embedding = ?", (value,))


@pytest.mark.parametrize("value", ["not base64 !", "[1.0, 2.0]", "[NaN, 1, 0, 0, 0, 0, 0, 0]"])
def test_a_bad_piece_is_noted_and_the_message_still_counts(tmp_path, value):
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())
    _patch_embedder(vmem)
    long_id = run(vmem.add(_long_text(), {"agent": "a"}))
    _spoil_piece(vmem, value)
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())
    assert _ids(res) == [long_id]
    assert "matched_span" not in res[0]
    assert "piece" in vmem.skipped_rows[long_id]


def test_a_piece_with_the_vector_of_its_row_does_not_win(tmp_path):
    """Rows and pieces are scored alike, also for very small vectors."""
    vmem = _make_store(tmp_path, long_text_pieces=True)
    run(vmem.init())

    async def tiny(text, task="search_document"):
        return [1e-9] + [0.0] * 7

    vmem.embed = tiny  # type: ignore[assignment]
    run(vmem.add(_long_text(), {"agent": "a"}))
    assert vmem._conn.execute("SELECT COUNT(*) FROM vector_pieces").fetchone()[0] > 0
    res = run(vmem.search("MATCHME", hybrid=False, limit=5))
    run(vmem.close())
    assert "matched_span" not in res[0]


def test_reranker_reads_the_span_of_a_plain_vector_hit():
    from taosmd.cross_encoder import CrossEncoderReranker

    seen = []

    class Stop(Exception):
        pass

    def tokenizer(queries, texts, **kwargs):
        seen.extend(texts)
        raise Stop

    class Session:
        def get_inputs(self):
            return []

    reranker = CrossEncoderReranker(onnx_path="/nonexistent/path")
    reranker._model_file = "dummy.onnx"
    reranker._session, reranker._tokenizer, reranker._tokenize_lock = Session(), tokenizer, None
    with pytest.raises(Stop):
        reranker._score("q", [{"text": _long_text(), "matched_span": [2500, 2507]}])
    assert seen == ["MATCHME"]
