"""Pure function to split long text into pieces for vector embedding."""

from __future__ import annotations


def later_pieces(text: str, first: int = 512, size: int = 450, overlap: int = 80) -> list[tuple[int, int]]:
    """Return (start, end) offsets splitting text into pieces for vector embedding.

    Standard library only, no model, no config.

    Rules:
    1. len(text) <= first returns [].
    2. Every non-blank character at index first or later is inside at least one piece.
    3. No piece is longer than size. The last piece ends at or after the last non-blank character.
    4. The first window starts overlap characters before first (or at 0).
    5. End of a piece: last sentence end in the second half of the window (after
       ``.``, ``!`` or ``?`` followed by whitespace, or after a newline); if none,
       last whitespace there; if none, exactly size characters. A window that
       reaches the end of the text takes all of the rest.
    6. Start of the next piece: first sentence start in the last overlap characters
       of the piece before; if none, first word start there; if none, end of the
       piece before minus overlap.
    7. A piece that is only whitespace is left out.
    8. ValueError unless first >= 1, size >= 2, 0 <= overlap < size // 2.
    9. Time grows in line with the text length.
    """
    if first < 1:
        raise ValueError("first must be >= 1")
    if size < 2:
        raise ValueError("size must be >= 2")
    if overlap < 0 or overlap >= size // 2:
        raise ValueError("overlap must be >= 0 and < size // 2")

    if len(text) <= first:
        return []

    pieces: list[tuple[int, int]] = []
    pos = max(0, first - overlap)
    while pos < len(text):
        end = _piece_end(text, pos, size)
        if text[pos:end].isspace():
            pos = end
            continue
        pieces.append((pos, end))
        if end == len(text):
            break
        # A piece is longer than size // 2 and overlap is smaller than that, so
        # the next start is always after this one and the next end after this end.
        pos = _next_start(text, end, overlap)
    return pieces


def _piece_end(text: str, pos: int, size: int) -> int:
    """End of the piece that starts at ``pos`` (rule 5)."""
    limit = pos + size
    if limit >= len(text):
        return len(text)
    half = pos + size // 2
    for end in range(limit, half, -1):
        last = text[end - 1]
        if last == "\n" or (last in ".!?" and text[end].isspace()):
            return end
    for end in range(limit, half, -1):
        if text[end - 1].isspace():
            return end
    return limit


def _next_start(text: str, end: int, overlap: int) -> int:
    """Start of the piece after the one that ends at ``end`` (rule 6)."""
    low = end - overlap
    words = [
        i for i in range(low, end)
        if not text[i].isspace() and text[i - 1].isspace()
    ]
    for start in words:
        before = start - 1
        while before > 0 and text[before].isspace() and text[before] != "\n":
            before -= 1
        if text[before] in ".!?\n":
            return start
    return words[0] if words else low
