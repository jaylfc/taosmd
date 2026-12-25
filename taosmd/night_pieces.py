"""Cut a session into pieces for the night work, with nothing lost.

Pure function, standard library only. Nothing uses it yet.
"""

from __future__ import annotations

from taosmd.text_pieces import _piece_end


def session_pieces(turns: list[dict], max_chars: int = 6000) -> list[list[dict]]:
    """Split ``turns`` into pieces of at most ``max_chars`` characters each.

    A turn is a dict with ``content`` and optionally ``role``, ``timestamp``,
    ``id``. A piece is a list of parts in the original order. A part is
    ``{"turn": <position>, "start": int, "end": int, "role", "timestamp",
    "id", "text": content[start:end]}``. Missing role is "unknown", missing
    timestamp or id is None. The input is never changed.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise ValueError(f"max_chars must be an int >= 200, got {type(max_chars).__name__}")
    if max_chars < 200:
        raise ValueError(f"max_chars must be >= 200, got {max_chars}")

    pieces: list[list[dict]] = []
    current: list[dict] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            pieces.append(current)
            current = []
            current_len = 0

    def make_part(pos: int, role: object, timestamp: object, turn_id: object,
                  content: str, start: int, end: int) -> dict:
        return {
            "turn": pos,
            "start": start,
            "end": end,
            "role": role,
            "timestamp": timestamp,
            "id": turn_id,
            "text": content[start:end],
        }

    for pos, turn in enumerate(turns):
        content = turn["content"]
        if not isinstance(content, str):
            raise TypeError(f"turn {pos} content is {type(content).__name__}, expected str")
        if not content.strip():
            continue
        role = turn.get("role", "unknown")
        timestamp = turn.get("timestamp")
        turn_id = turn.get("id")
        n = len(content)

        if n <= max_chars:
            if current_len + n > max_chars:
                flush()
            current.append(make_part(pos, role, timestamp, turn_id, content, 0, n))
            current_len += n
        else:
            flush()
            spans: list[tuple[int, int]] = []
            start = 0
            while start < n:
                end = _piece_end(content, start, max_chars)
                spans.append((start, end))
                start = end
            for start, end in spans[:-1]:
                pieces.append([make_part(pos, role, timestamp, turn_id, content, start, end)])
            last_start, last_end = spans[-1]
            current = [make_part(pos, role, timestamp, turn_id, content, last_start, last_end)]
            current_len = last_end - last_start

    if current:
        pieces.append(current)
    return pieces
