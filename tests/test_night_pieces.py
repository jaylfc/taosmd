"""Tests for session_pieces in taosmd.night_pieces"""

from __future__ import annotations

import random

import pytest

from taosmd.night_pieces import session_pieces

MAX_CHARS = 6000


def _piece_text(piece):
    return "".join(part["text"] for part in piece)


def _make_session(rng):
    """Build one session exercising every content category."""
    turns = [
        {"content": "", "role": "user"},                                              # empty
        {"content": " \t\n ", "timestamp": 7},                                        # whitespace only
        {"content": "a" * MAX_CHARS, "role": "assistant", "id": "t-at"},              # exactly at
        {"content": "a" * (MAX_CHARS - 1), "id": "t-below"},                          # one below
        {"content": "a" * (MAX_CHARS + 1), "role": "user"},                           # one above (split)
        {"content": "😀🎉" * ((MAX_CHARS * 3) // 4), "role": "assistant"},           # no spaces, long
        {"content": ("line one\nline two\n😀\n" * 50), "role": "user"},               # newlines + emoji
    ]
    for _ in range(rng.randint(0, 10)):
        n = rng.randint(0, MAX_CHARS // 2)
        content = "".join(rng.choices("hello world\n\t😀🎉 あなた  ", k=n))
        turns.append({
            "content": content,
            "role": rng.choice(["user", "assistant", "system", None]),
            "timestamp": rng.randint(0, 10 ** 9) if rng.random() < 0.8 else None,
            "id": f"t-{rng.randint(0, 10 ** 6)}" if rng.random() < 0.8 else None,
        })
    return turns


# Nothing lost: parts of every turn joined equal its content
def test_joined_parts_equal_content():
    rng = random.Random(20261225)
    for trial in range(200):
        turns = _make_session(rng)
        pieces = session_pieces(turns, max_chars=MAX_CHARS)
        by_turn: dict[int, list[str]] = {}
        for piece in pieces:
            for part in piece:
                by_turn.setdefault(part["turn"], []).append(part["text"])
        for pos, turn in enumerate(turns):
            content = turn["content"]
            if isinstance(content, str) and content.strip():
                assert "".join(by_turn.get(pos, [])) == content, f"trial {trial} turn {pos}"
            else:
                assert pos not in by_turn, f"trial {trial} turn {pos} gave parts despite empty content"


# No piece longer than max_chars, no empty piece
def test_piece_length_limits():
    rng = random.Random(7)
    for _ in range(100):
        turns = _make_session(rng)
        pieces = session_pieces(turns, max_chars=MAX_CHARS)
        for piece in pieces:
            assert piece, "empty piece"
            assert len(_piece_text(piece)) <= MAX_CHARS


# Order kept; role, timestamp and id carried on every part of a split turn
def test_order_and_split_fields():
    turns = [
        {"content": "short", "role": "user", "timestamp": 1, "id": "i1"},
        {"content": "a" * (MAX_CHARS + 500), "role": "assistant", "timestamp": 2, "id": "i2"},
        {"content": "tail", "role": "user", "timestamp": 3, "id": "i3"},
    ]
    pieces = session_pieces(turns, max_chars=MAX_CHARS)
    flat = [part for piece in pieces for part in piece]
    assert [part["turn"] for part in flat] == [0, 1, 1, 2]
    for part in flat:
        if part["turn"] == 1:
            assert part["role"] == "assistant"
            assert part["timestamp"] == 2
            assert part["id"] == "i2"
    assert flat[0]["text"] == "short"
    assert flat[-1]["text"] == "tail"
    assert "".join(part["text"] for part in flat if part["turn"] == 1) == "a" * (MAX_CHARS + 500)


# A cut lands after a sentence end when there is one in the second half
def test_cut_after_sentence_end():
    head = "x" * (MAX_CHARS // 2 + 10)
    content = head + ". rest of the sentence " + "y" * 4000
    pieces = session_pieces([{"content": content}], max_chars=MAX_CHARS)
    first = pieces[0]
    assert len(first) == 1
    assert first[0]["text"].endswith(".")
    assert first[0]["end"] == len(first[0]["text"])
    joined = "".join(part["text"] for piece in pieces for part in piece)
    assert joined == content


# Empty list gives an empty list
def test_empty_input():
    assert session_pieces([]) == []


# Error cases: non-str content names position and type
@pytest.mark.parametrize("content", [123, 3.14, None, ["a"], {"a": 1}, True])
def test_type_error_non_str_content(content):
    with pytest.raises(TypeError) as exc:
        session_pieces([{"content": "ok"}, {"content": content}], max_chars=MAX_CHARS)
    message = str(exc.value)
    assert "turn 1" in message
    assert type(content).__name__ in message


# Error cases: bad max_chars
@pytest.mark.parametrize("bad", [True, False, "6000", 6000.0, None, [1]])
def test_value_error_max_chars_type(bad):
    with pytest.raises(ValueError):
        session_pieces([{"content": "hi"}], max_chars=bad)


@pytest.mark.parametrize("bad", [199, 0, -1, -500])
def test_value_error_max_chars_too_small(bad):
    with pytest.raises(ValueError):
        session_pieces([{"content": "hi"}], max_chars=bad)


# Default max_chars
def test_default_max_chars():
    content = "a" * 7000
    pieces = session_pieces([{"content": content}])
    assert pieces
    for piece in pieces:
        assert len(_piece_text(piece)) <= 6000
    assert sum(len(_piece_text(piece)) for piece in pieces) == len(content)


# Missing role, timestamp and id
def test_missing_fields_defaults():
    pieces = session_pieces([{"content": "hi there"}])
    part = pieces[0][0]
    assert part["role"] == "unknown"
    assert part["timestamp"] is None
    assert part["id"] is None


# Input is never changed
def test_input_not_mutated():
    turns = [{"content": "keep me", "role": "user", "id": "i"}]
    before = [dict(t) for t in turns]
    session_pieces(turns, max_chars=MAX_CHARS)
    assert turns == before


# One text of 2,000,000 characters: count the parts
def test_two_million_characters():
    content = "word " * 400000
    assert len(content) == 2_000_000
    pieces = session_pieces([{"content": content}], max_chars=MAX_CHARS)
    count = len(pieces)
    assert count == -(-len(content) // MAX_CHARS), count
    joined = "".join(part["text"] for piece in pieces for part in piece)
    assert joined == content
    for piece in pieces:
        assert len(_piece_text(piece)) <= MAX_CHARS


# Point 7: role None counts as missing
def test_role_none_becomes_unknown():
    pieces = session_pieces([{"content": "hi", "role": None}])
    assert pieces[0][0]["role"] == "unknown"


# Point 7: missing content key raises TypeError like wrong type
def test_missing_content_key_type_error():
    with pytest.raises(TypeError) as exc:
        session_pieces([{"role": "user"}])
    message = str(exc.value)
    assert "turn 0" in message
    assert "content" in message


# Point 7: max_chars=200 accepted
def test_max_chars_200_accepted():
    content = ("hello world. " * 40).strip()
    pieces = session_pieces([{"content": content, "role": "user"}], max_chars=200)
    assert pieces
    joined = "".join(part["text"] for piece in pieces for part in piece)
    assert joined == content
    for piece in pieces:
        assert len(_piece_text(piece)) <= 200
