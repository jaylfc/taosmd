"""Pieces of a session for the night work, and the strict model calls on them.

``session_pieces`` cuts a session with nothing lost. ``summarise_piece`` and
``facts_of_piece`` ask a model about one piece; a failed or cut answer raises
``PieceFailed`` and is never a result. Nothing uses this module yet.
"""

from __future__ import annotations

import json

import httpx

from taosmd.llm_complete import _family, llm_complete_strict
from taosmd.prompts import piece_facts_prompt, piece_summary_prompt
from taosmd.text_pieces import _piece_end


def session_pieces(turns: list[dict], max_chars: int = 6000) -> list[list[dict]]:
    """Split ``turns`` into pieces of at most ``max_chars`` characters each.

    A turn is a dict with ``content`` and optionally ``role``, ``timestamp``,
    ``id``. A piece is a list of parts in the original order. A part is
    ``{"turn": <position>, "start": int, "end": int, "role", "timestamp",
    "id", "text": content[start:end]}``. Missing role is "unknown", missing
    timestamp or id is None. A turn with only whitespace gives no part.
    The input is never changed.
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
        if "content" not in turn:
            raise TypeError(f"turn {pos} content is missing, expected str")
        content = turn["content"]
        if not isinstance(content, str):
            raise TypeError(f"turn {pos} content is {type(content).__name__}, expected str")
        if not content.strip():
            continue
        role = turn.get("role")
        if role is None:
            role = "unknown"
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


class PieceFailed(Exception):
    """A strict night call failed. Never contains session text."""

    def __init__(self, model: str, reason: str, detail: str = ""):
        allowed = {"http", "timeout", "too_long", "cut", "empty", "unreadable", "context"}
        if reason not in allowed:
            raise ValueError(f"unknown reason: {reason}")
        self.reason = reason
        self.model = model
        msg = f"model={model} reason={reason}"
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)


def _piece_text(piece: list[dict]) -> str:
    return "\n".join(f"{part.get('role', 'unknown')}: {part.get('text', '')}" for part in piece)


def _strip_fence(text: str) -> str:
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if not lines:
        return s
    # drop opening fence line
    inner = lines[1:]
    if inner and inner[-1].strip().startswith("```"):
        inner = inner[:-1]
    return "\n".join(inner).strip()


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _line_in_part(source_line: str, part_text: str) -> bool:
    needle = _normalize_ws(source_line)
    if not needle:
        return False
    return needle in _normalize_ws(part_text)


async def _strict_json(
    client: httpx.AsyncClient,
    llm_url: str,
    model: str,
    prompt: str,
    *,
    num_ctx: int,
    **kw,
) -> object:
    """The parsed JSON of one complete answer, or PieceFailed."""
    api = kw.pop("api", "")
    if api not in ("ollama", "openai"):
        api = await _family(llm_url, client)
    try:
        result = await llm_complete_strict(
            client, llm_url, model, prompt, api=api, num_ctx=num_ctx, **kw
        )
    except httpx.TimeoutException as e:
        raise PieceFailed(model, "timeout") from e
    except httpx.DecodingError as e:
        raise PieceFailed(model, "unreadable") from e
    except httpx.HTTPStatusError as e:
        reason = "too_long" if e.response.status_code == 400 else "http"
        raise PieceFailed(model, reason, f"status={e.response.status_code}") from e
    except httpx.HTTPError as e:
        raise PieceFailed(model, "http") from e

    stop_reason = result.get("stop_reason")
    if stop_reason != "stop":
        raise PieceFailed(model, "cut", f"stop_reason={stop_reason!r}")

    prompt_tokens = result.get("prompt_tokens")
    output_tokens = result.get("output_tokens")
    # num_ctx is only sent to Ollama, so it says nothing about another server.
    if (
        api == "ollama"
        and isinstance(prompt_tokens, int)
        and isinstance(output_tokens, int)
        and prompt_tokens + output_tokens > num_ctx
    ):
        raise PieceFailed(model, "context", f"used={prompt_tokens + output_tokens} num_ctx={num_ctx}")

    text = result.get("text")
    if text is None or (isinstance(text, str) and not text.strip()):
        raise PieceFailed(model, "empty")
    if not isinstance(text, str):
        raise PieceFailed(model, "unreadable")
    try:
        return json.loads(_strip_fence(text))
    except (ValueError, RecursionError):
        # No cause: a JSON error carries the whole answer.
        raise PieceFailed(model, "unreadable") from None


async def summarise_piece(
    piece: list[dict],
    client: httpx.AsyncClient,
    llm_url: str,
    model: str,
    *,
    agent_name: str,
    num_ctx: int = 8192,
    max_tokens: int = 800,
    timeout: float = 120,
    **kw,
) -> dict:
    """``{"narrative", "outcomes", "lessons"}`` of one piece, or PieceFailed.

    ``kw`` goes to ``llm_complete_strict`` (api, temperature, seed, data_dir).
    """
    prompt = piece_summary_prompt(_piece_text(piece), agent_name=agent_name)
    obj = await _strict_json(
        client,
        llm_url,
        model,
        prompt,
        num_ctx=num_ctx,
        max_tokens=max_tokens,
        timeout=timeout,
        **kw,
    )
    if not isinstance(obj, dict):
        raise PieceFailed(model, "unreadable")
    narrative = obj.get("narrative")
    outcomes = obj.get("outcomes")
    lessons = obj.get("lessons")
    if not isinstance(narrative, str):
        raise PieceFailed(model, "unreadable")
    if not narrative.strip():
        raise PieceFailed(model, "empty")
    if not isinstance(outcomes, list) or not all(isinstance(x, str) for x in outcomes):
        raise PieceFailed(model, "unreadable")
    if not isinstance(lessons, list) or not all(isinstance(x, str) for x in lessons):
        raise PieceFailed(model, "unreadable")
    return {"narrative": narrative, "outcomes": outcomes, "lessons": lessons}


async def facts_of_piece(
    piece: list[dict],
    client: httpx.AsyncClient,
    llm_url: str,
    model: str,
    *,
    agent_name: str,
    num_ctx: int = 8192,
    max_tokens: int = 800,
    timeout: float = 120,
    **kw,
) -> dict:
    """``{"facts": [...], "dropped": n}`` of one piece, or PieceFailed.

    A fact whose ``source_line`` is not word for word in one part is dropped.
    """
    prompt = piece_facts_prompt(_piece_text(piece), agent_name=agent_name)
    obj = await _strict_json(
        client,
        llm_url,
        model,
        prompt,
        num_ctx=num_ctx,
        max_tokens=max_tokens,
        timeout=timeout,
        **kw,
    )
    if not isinstance(obj, list):
        raise PieceFailed(model, "unreadable")

    facts = []
    dropped = 0
    for item in obj:
        if not isinstance(item, dict):
            dropped += 1
            continue
        subject = item.get("subject")
        predicate = item.get("predicate")
        obj_text = item.get("object")
        source_line = item.get("source_line")
        if not all(isinstance(v, str) and v.strip() for v in (subject, predicate, obj_text, source_line)):
            dropped += 1
            continue
        matched = None
        for part in piece:
            part_text = part.get("text", "")
            if isinstance(part_text, str) and _line_in_part(source_line, part_text):
                matched = part
                break
        if matched is None:
            dropped += 1
            continue
        facts.append({
            "subject": subject,
            "predicate": predicate,
            "object": obj_text,
            "source_line": source_line,
            "turn": matched.get("turn"),
            "id": matched.get("id"),
            "timestamp": matched.get("timestamp"),
        })
    return {"facts": facts, "dropped": dropped}
