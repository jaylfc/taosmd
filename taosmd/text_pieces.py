"""Pure function to split long text into pieces for vector embedding."""

from __future__ import annotations


def later_pieces(text: str, first: int = 512, size: int = 450, overlap: int = 80) -> list[tuple[int, int]]:
    """Return (start, end) offsets splitting text into pieces for vector embedding.

    Standard library only, no model, no config.

    Rules:
    1. len(text) <= first returns [].
    2. Every non-blank character at index first or later is inside at least one piece.
    3. No piece is longer than size. The last piece ends at or after the last non-blank character.
    4. The first piece starts at most overlap characters before first, and never after first.
    5. End of a piece: last sentence end in second half of window;
       if none, last whitespace in second half; if none, exactly size characters.
    6. Start of next piece: first sentence start in last overlap chars of previous piece;
       if none, first word start there; if none, end of piece before minus overlap.
    7. A piece that is only whitespace is left out.
    8. ValueError unless first >= 1, size >= 2, 0 <= overlap < size // 2.
       That bound is what makes each step move forward.
    9. Time grows in line with text length; do not slice the rest of the text again in each step.
    """
    # Rule 8: Validate arguments
    if first < 1:
        raise ValueError("first must be >= 1")
    if size < 2:
        raise ValueError("size must be >= 2")
    if overlap < 0 or overlap >= size // 2:
        raise ValueError("overlap must be >= 0 and < size // 2")

    # Rule 1: Short text
    if len(text) <= first:
        return []

    pieces: list[tuple[int, int]] = []
    pos = max(0, first - overlap)  # Rule 4

    while pos < len(text):
        window_end = min(pos + size, len(text))
        half = size // 2
        second_half_start = pos + half

        # Rule 5: Find piece end
        piece_end = window_end  # Default: exactly size chars (or to end of text)

        if second_half_start < window_end:
            # Look for the last sentence end in the second half
            # (`.`, `!`, `?` followed by whitespace)
            found_sentence_end = False

            for i in range(window_end - 1, second_half_start - 1, -1):
                if text[i] in '.!?':
                    if i + 1 < len(text) and text[i + 1] in ' \n':
                        piece_end = min(i + 2, window_end)
                        found_sentence_end = True
                        break
                    elif i + 1 >= window_end:
                        piece_end = i + 1
                        found_sentence_end = True
                        break

            if not found_sentence_end:
                # Look for the last whitespace in the second half
                for i in range(window_end - 1, second_half_start - 1, -1):
                    if text[i] in ' \n':
                        piece_end = i + 1
                        break
                # If no whitespace found, piece_end stays at window_end

        # Rule 7: Skip whitespace-only pieces
        if pos < piece_end and text[pos:piece_end].strip() == '':
            pos = piece_end
            continue

        pieces.append((pos, piece_end))

        # If this piece reaches or beyond the end of text, we're done (rule 3)
        if piece_end >= len(text):
            break

        # Rule 6: Find next piece start
        overlap_start = max(piece_end - overlap, pos)

        next_pos = None

        # Look for "sentence start" in [overlap_start, piece_end)
        for i in range(overlap_start, piece_end):
            if text[i] in '.!?':
                if i + 1 < len(text) and text[i + 1] in ' \n':
                    next_pos = i + 2
                    if next_pos > piece_end:
                        next_pos = piece_end
                    break
                elif i + 1 >= piece_end or i + 1 >= len(text):
                    next_pos = i + 1
                    break

        # If no sentence start, try first word start
        if next_pos is None:
            for i in range(overlap_start, piece_end):
                if text[i] not in ' \n':
                    next_pos = i
                    break

        # If no word start, use end of piece minus overlap
        if next_pos is None:
            next_pos = piece_end - overlap

        # Ensure progress (rule 8 guarantees overlap < size // 2 moves forward)
        if next_pos <= pos:
            next_pos = pos + 1

        pos = next_pos

    return pieces
