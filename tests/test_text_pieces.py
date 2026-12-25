"""Tests for later_pieces in taosmd.text_pieces"""

from __future__ import annotations

import random

import pytest

from taosmd.text_pieces import later_pieces


# Rule 1: short text
def test_short_texts_return_empty():
    assert later_pieces("") == []
    assert later_pieces("a" * 511) == []
    assert later_pieces("a" * 512) == []
    assert later_pieces("a" * 513) == [(432, 513)]


# Rule 8: ValueError for bad arguments
@pytest.mark.parametrize("bad_first", [-1, 0])
def test_value_error_bad_first(bad_first: int):
    with pytest.raises(ValueError):
        later_pieces("a" * 600, first=bad_first)


@pytest.mark.parametrize("bad_size", [0, 1])
def test_value_error_bad_size(bad_size: int):
    with pytest.raises(ValueError):
        later_pieces("a" * 600, size=bad_size)


@pytest.mark.parametrize("bad_overlap", [-1, 225, 300])
def test_value_error_bad_overlap(bad_overlap: int):
    with pytest.raises(ValueError):
        later_pieces("a" * 600, overlap=bad_overlap)


# Rule 2: words at various positions are inside pieces
def test_word_at_600_is_covered():
    text = "a" * 599 + "word" + "a" * 100
    pieces = later_pieces(text, first=512, size=200, overlap=50)
    covered = any(start <= 599 < end for start, end in pieces)
    assert covered, f"Word at position 599 not covered by pieces {pieces}"


def test_word_at_5000_is_covered():
    text = "a" * 4999 + "word" + "a" * 100
    pieces = later_pieces(text, first=512, size=500, overlap=100)
    covered = any(start <= 4999 < end for start, end in pieces)
    assert covered, f"Word at position 4999 not covered by pieces {pieces}"


# Rule 3: piece length limits
def test_no_piece_longer_than_size():
    size = 100
    for length in range(513, 2000):
        text = ".".join(["word"] * (length // 5))
        pieces = later_pieces(text, first=512, size=size, overlap=20)
        for start, end in pieces:
            assert end - start <= size, f"Piece of length {end-start} exceeds size {size}"


# Rule 4: first piece start boundary
def test_first_piece_start_boundary():
    pieces = later_pieces("a" * 1000, first=500, size=200, overlap=50)
    assert pieces[0][0] == 450
    assert later_pieces("a" * 30, first=5, size=20, overlap=9)[0][0] == 0


# Rule 5: where a piece ends
def test_prose_pieces_end_at_sentence_ends():
    text = " ".join(f"Clause number {i} ends here." for i in range(200))
    pieces = later_pieces(text)
    assert len(pieces) > 5
    for start, end in pieces[:-1]:
        assert text[start:end].endswith("."), text[start:end]
        assert text[end] == " "


@pytest.mark.parametrize("text, first_piece", [
    ("aaaaaaa. bbbbbbbbbbbb", (0, 8)),       # sentence end
    ("aaaaaa\nb cccccccccc", (0, 7)),        # a newline is a sentence end
    ("aaaaaaa xx.Yyyyyyyyyy", (0, 8)),       # the window ends after a dot inside a word
    ("aaaaaa\tbbbbbbbbbbbb", (0, 7)),        # a tab is whitespace
    ("aaaaaaaaaaaaaaaaaaaaa", (0, 11)),      # nothing to cut at
])
def test_piece_end(text, first_piece):
    assert later_pieces(text, first=1, size=11, overlap=2)[0] == first_piece


def test_the_last_window_takes_the_rest():
    assert later_pieces("aaaaaa. bbb", first=1, size=11, overlap=2) == [(0, 11)]


# Rule 6: where the next piece starts
@pytest.mark.parametrize("text, start", [
    ("aaaaaaaaaa bb. Cc dd. ffffffffffff", 15),  # sentence start before word start
    ("aaaaaaaaaaaaa bb cc dd fffffffffffff", 14),  # first word start, not inside "aaa"
    ("a" * 40, 12),                                  # neither: end minus overlap
])
def test_next_start(text, start):
    pieces = later_pieces(text, first=1, size=22, overlap=10)
    assert pieces[1][0] == start, pieces


# Rule 7: whitespace-only pieces are left out
def test_whitespace_pieces_skipped():
    text = "a" * 512 + " " * 200 + "b" * 100
    pieces = later_pieces(text, first=512, size=200, overlap=50)
    # No piece should be whitespace-only
    for start, end in pieces:
        piece_text = text[start:end]
        assert piece_text.strip() != '', f"Whitespace-only piece found: {piece_text!r}"


# Rule 6: starts and ends go up
def test_starts_and_ends_monotonic():
    text = ("sentence one. sentence two. sentence three. sentence four. "
            "sentence five. sentence six. sentence seven. sentence eight. ")
    pieces = later_pieces(text, first=10, size=50, overlap=10)
    starts = [p[0] for p in pieces]
    ends = [p[1] for p in pieces]
    assert starts == sorted(set(starts)), f"Starts not monotonic: {starts}"
    assert ends == sorted(set(ends)), f"Ends not monotonic: {ends}"


# Rule 2, 3, 4 and 7, and starts/ends monotonic
def _make_random_text(rng):
    """Generate a random text guaranteed to be at least 2000 chars long."""
    num_words = rng.randint(50, 300)
    parts = []
    for _ in range(num_words):
        word_len = rng.randint(1, 20)
        # 90% normal words, 10% long words without spaces, newlines, CJK, emoji
        choice = rng.random()
        if choice < 0.7:
            word = ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=word_len))
            parts.append(word)
        elif choice < 0.8:
            word = 'A' * word_len  # no spaces inside
            parts.append(word)
        elif choice < 0.9:
            parts.append('\n')
        else:
            # CJK characters and emoji without spaces
            parts.append(''.join(rng.choices('您好世界😀🎉', k=word_len)))
    text = ' '.join(parts)
    # Ensure at least 2000 chars by repeating
    while len(text) < 2000:
        text += ' ' + text
    return text[:rng.randint(3000, 5000)]


def test_random_texts_rules():
    """About 200 random texts from a fixed seed: check rules 2, 3, 4 and 7,
    and that starts and ends both go up."""
    rng = random.Random(42)

    for _ in range(200):
        text = _make_random_text(rng)

        pieces = later_pieces(text, first=50, size=80, overlap=20)

        # Rule 2: every non-blank char at index first or later is inside at least one piece
        for i in range(max(0, 50), len(text)):
            covered = any(start <= i < end for start, end in pieces)
            if text[i] != ' ' and text[i] != '\n':
                assert covered, f"Uncovered non-blank at index {i} in text of length {len(text)}"

        # Rule 3: no piece longer than size
        for start, end in pieces:
            assert end - start <= 80, f"Piece of length {end-start} exceeds size 80"

        # Rule 4: first piece starts at most overlap before first
        assert 30 <= pieces[0][0] <= 50, f"First piece starts at {pieces[0][0]}"

        # Rule 7: no whitespace-only pieces
        for start, end in pieces:
            assert text[start:end].strip() != '', "Whitespace-only piece found"

        # Monotonicity: starts and ends both go up
        starts = [p[0] for p in pieces]
        ends = [p[1] for p in pieces]
        assert starts == sorted(set(starts)), f"Starts not monotonic: {starts}"
        assert ends == sorted(set(ends)), f"Ends not monotonic: {ends}"


# Hard cut test: no spaces
def test_hard_cuts_no_spaces():
    """One 5,000 character string without any space: hard cuts, all covered."""
    text = "A" * 5000
    pieces = later_pieces(text, first=512, size=450, overlap=80)
    # All non-blank characters at index 512 or later must be covered
    for i in range(512, len(text)):
        covered = any(start <= i < end for start, end in pieces)
        assert covered, f"Uncovered position {i} in text of length {len(text)}"
    # Last piece must end at or after last char
    assert pieces[-1][1] >= len(text)


# Large text test (rule 9: time grows linearly)
def test_large_text():
    """1,000,000 characters give a result that covers the last word."""
    text = "word" * (1000000 // 4)
    pieces = later_pieces(text, first=512, size=1000, overlap=200)
    # Cover last word
    assert pieces[-1][1] >= len(text)
    # Should have some pieces
    assert len(pieces) > 1
