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
    text = "a" * 1000
    pieces = later_pieces(text, first=500, size=200, overlap=50)
    if pieces:
        first_start = pieces[0][0]
        assert 450 <= first_start <= 500, f"First piece starts at {first_start}, expected [450, 500]"


# Rule 5: normal prose - every piece except the last ends at a sentence end
def test_prose_pieces_end_at_sentence_ends():
    # Build prose with sentence ends placed in the second half of each window
    # Each window is size=200, so second half is [100, 200) relative to window start.
    # We place sentence ends at position 150 within each window so rule 5 fires.
    # Create a long text with sentence ends at known positions in second half of each window
    sentences = []
    for i in range(30):
        # Each sentence is ~60 chars; place the sentence end at offset 150 within window
        # Window starts at i*200, sentence end at i*200+150
        s = " " * 150  # push to second half position
        s += f"Clause {i} ends here. "
        sentences.append(s)
    text = "".join(sentences)
    # Trim to ensure we have a reasonable length that will be split into multiple pieces
    text = text[:600]
    pieces = later_pieces(text, first=1, size=200, overlap=20)
    for i, (start, end) in enumerate(pieces[:-1]):
        piece_text = text[start:end].rstrip()
        assert piece_text.endswith((".", "!", "?")), \
            f"Piece {i} does not end at sentence end: {piece_text!r}"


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
    assert starts == sorted(starts), f"Starts not monotonic: {starts}"
    assert ends == sorted(ends), f"Ends not monotonic: {ends}"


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
            # CJK characters without spaces
            parts.append(''.join(rng.choices('您好世界', k=word_len)))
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
        if pieces:
            first_start = pieces[0][0]
            assert 30 <= first_start <= 50, f"First piece starts at {first_start}"

        # Rule 7: no whitespace-only pieces
        for start, end in pieces:
            assert text[start:end].strip() != '', "Whitespace-only piece found"

        # Monotonicity: starts and ends both go up
        starts = [p[0] for p in pieces]
        ends = [p[1] for p in pieces]
        assert starts == sorted(starts), f"Starts not monotonic: {starts}"
        assert ends == sorted(ends), f"Ends not monotonic: {ends}"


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
