"""OpenAI-compatible reader backend shared by the LoCoMo and LongMemEval runners.

Opt-in (``--llm-backend openai``). It POSTs ``{base}/v1/chat/completions`` with
model, messages and temperature (always sent), plus ``max_tokens``, a top-level
``reasoning_effort``, ``top_p``, ``top_k``, ``min_p``, ``presence_penalty`` and
``repetition_penalty`` only when they are set. A bearer token is read only from
the environment variable named by ``--api-key-env``, never from argv.

Only ``message.content`` is ever returned as the answer. ``reasoning_content``
is counted, never scored: the judge sees the answer text alone.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from urllib.parse import urlsplit, urlunsplit

REASONING_EFFORTS = ("off", "low", "high", "xhigh")

#: Stands in for the host when no ``--endpoint-label`` is given.
DEFAULT_ENDPOINT_LABEL = "redacted"


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class _RefuseToken(argparse.Action):
    """``--api-key`` exists only to refuse a token on argv (argv is readable by
    every local user), and so that it is not taken as an abbreviation of
    ``--api-key-env``. The value is never echoed."""

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error("a token is not accepted on the command line; put it in an "
                     "environment variable and name that with --api-key-env")


def add_cli_flags(p: argparse.ArgumentParser) -> None:
    """The reader flags both runners share (``--llm-backend`` is per runner)."""
    p.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default=None,
                   help="openai backend: sent as the top-level reasoning_effort field. "
                        "Unset (the default) sends no field.")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="openai backend: sent as max_tokens (reasoning plus answer on "
                        "most gateways). Unset sends no field.")
    p.add_argument("--top-p", type=float, default=None,
                   help="openai backend: sent as top_p only when set.")
    p.add_argument("--min-p", type=float, default=None,
                   help="openai backend: sent as the top-level min_p only when set.")
    p.add_argument("--presence-penalty", type=float, default=None,
                   help="openai backend: sent as presence_penalty only when set.")
    p.add_argument("--repetition-penalty", type=float, default=None,
                   help="openai backend: sent as the top-level repetition_penalty only "
                        "when set. Distinct from the Ollama --repeat-penalty.")
    p.add_argument("--api-key-env", default=None, metavar="VAR",
                   help="openai backend: name of an environment variable holding a bearer "
                        "token. The token itself is never accepted on the command line.")
    p.add_argument("--api-key", action=_RefuseToken, help=argparse.SUPPRESS)
    p.add_argument("--system-prefix-file", default=None, metavar="PATH",
                   help="openai backend: prepend a system message with this file's exact "
                        "contents to every reader request, so the engine's prefix cache "
                        "applies. Its sha256 is recorded.")
    p.add_argument("--endpoint-label", default=None, metavar="LABEL",
                   help="openai backend: label that replaces the endpoint host in the "
                        f"results file (default '{DEFAULT_ENDPOINT_LABEL}').")
    p.add_argument("--guidance-as-system", action="store_true",
                   help="Product mode, any backend: send the fixed answer_context guidance "
                        "as a system message and the context plus question as the user "
                        "message. Off by default (payloads unchanged).")
    p.add_argument("--taostask-ref", default=None, metavar="REF",
                   help="taOStask GPU queue job id or lease id the run operates under, "
                        "recorded verbatim in the results provenance.")


def openai_flag_problems(args, backend: str) -> list[str]:
    """Flags that only mean something on the openai backend."""
    if backend == "openai":
        return []
    names = ("reasoning_effort", "max_tokens", "api_key_env", "system_prefix_file",
             "endpoint_label", "top_p", "min_p", "presence_penalty", "repetition_penalty")
    return [f"--{n.replace('_', '-')} needs --llm-backend openai"
            for n in names if getattr(args, n, None) is not None]


def bearer_headers(api_key_env: str | None) -> dict:
    """``Authorization`` header from the named env var; {} when none is named.

    Raises ValueError when the variable is named but empty, so a run never
    goes out unauthenticated by accident.
    """
    if not api_key_env:
        return {}
    if not _ENV_NAME.fullmatch(api_key_env):
        raise ValueError("--api-key-env takes the name of an environment variable, not a value")
    token = os.environ.get(api_key_env, "")
    if not token:
        raise ValueError(f"--api-key-env names {api_key_env}, which is unset or empty")
    return {"Authorization": f"Bearer {token}"}


def load_system_prefix(path: str | None) -> tuple[str | None, str | None]:
    """``(contents, sha256)`` of the prefix file, read as exact UTF-8 bytes."""
    if not path:
        return None, None
    with open(path, "rb") as f:
        raw = f.read()
    return raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()


def redact_url(url: str, label: str | None) -> str:
    """The base URL with its host replaced by ``label`` (scheme, port, path kept)."""
    parts = urlsplit(url)
    netloc = label or DEFAULT_ENDPOINT_LABEL
    if parts.port is not None:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def build_messages(user: str, *, system_prefix: str | None = None,
                   system: str | None = None) -> list[dict]:
    """Chat messages: at most one system message, then the user message.

    The prefix file comes first, byte for byte, and the guidance (when sent as
    system) follows it in the same message, so templates that accept a single
    leading system message still work and the cached prefix is unchanged.
    """
    sys_text = (system_prefix or "") + (system or "")
    messages = [{"role": "system", "content": sys_text}] if sys_text else []
    messages.append({"role": "user", "content": user})
    return messages


#: Gateway response headers recorded per request (null when absent), so queue
#: and model-swap time can be deducted from wall time.
GATEWAY_HEADERS = (
    ("queue_wait_ms", "X-Taos-Queue-Wait-Ms", float),
    ("upstream_ms", "X-Taos-Upstream-Ms", float),
    ("job_id", "X-Taos-Job-Id", str),
)


def gateway_headers(headers) -> dict:
    """The taOS gateway timing headers; absent or unparseable values are None."""
    out = {}
    for key, name, cast in GATEWAY_HEADERS:
        raw = headers.get(name) if headers is not None else None
        try:
            out[key] = cast(raw) if raw is not None else None
        except ValueError:
            out[key] = None
    return out


def parse_chat_response(body: dict) -> tuple[str, dict]:
    """``(answer, meta)`` from a /v1/chat/completions body.

    The answer is ``message.content`` stripped, never ``reasoning_content``.
    ``reasoning_tokens`` comes from ``usage.completion_tokens_details`` when
    present, else the character length of ``reasoning_content`` (its source is
    recorded). ``answer_tokens`` is completion minus reasoning only when both
    come from usage, the whole completion when there was no reasoning, and
    None when the split is unknown. ``cached_tokens`` is the part of the prompt
    the server took from its cache, None when it does not say.
    """
    choices = body.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    usage = body.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    source = "usage" if reasoning_tokens is not None else None
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    reasoning_text = msg.get("reasoning_content")
    if reasoning_tokens is None and reasoning_text:
        reasoning_tokens, source = len(reasoning_text), "reasoning_content_chars"
    if completion_tokens is None:
        answer_tokens = None
    elif source == "usage":
        answer_tokens = completion_tokens - reasoning_tokens
    elif source is None:
        answer_tokens = completion_tokens
    else:
        answer_tokens = None
    return content, {
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_tokens_source": source,
        "answer_tokens": answer_tokens,
    }


async def openai_chat(client, base_url: str, *, model: str, messages: list[dict],
                      temperature: float, max_tokens: int | None = None,
                      reasoning_effort: str | None = None, headers: dict | None = None,
                      timeout: float | None = None, top_p: float | None = None,
                      top_k: int | None = None, min_p: float | None = None,
                      presence_penalty: float | None = None,
                      repetition_penalty: float | None = None) -> tuple[str, dict]:
    """One reader request; returns ``(answer, meta)``. HTTP errors raise."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if min_p is not None:
        payload["min_p"] = min_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    kw: dict = {"json": payload, "headers": headers or {}}
    if timeout is not None:
        kw["timeout"] = timeout
    t0 = time.monotonic()
    resp = await client.post(f"{base_url}/v1/chat/completions", **kw)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    resp.raise_for_status()
    content, meta = parse_chat_response(resp.json())
    meta["wall_ms"] = wall_ms
    meta.update(gateway_headers(getattr(resp, "headers", None)))
    return content, meta


class ReaderRequestError(RuntimeError):
    """A reader request failed. The message names the original error type and
    has the endpoint host replaced by its label, so it is safe to log and to
    write to a results file."""


class ReaderConfig:
    """Everything the openai reader needs, resolved once per run."""

    def __init__(self, *, base_url: str, model: str, temperature: float,
                 max_tokens: int | None, reasoning_effort: str | None,
                 api_key_env: str | None, system_prefix_file: str | None,
                 endpoint_label: str | None, guidance_as_system: bool,
                 taostask_ref: str | None, top_p: float | None = None,
                 top_k: int | None = None, min_p: float | None = None,
                 presence_penalty: float | None = None,
                 repetition_penalty: float | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.headers = bearer_headers(api_key_env)
        self.system_prefix, self.system_prefix_sha256 = load_system_prefix(system_prefix_file)
        self.endpoint = redact_url(self.base_url, endpoint_label)
        self._host = urlsplit(self.base_url).hostname or ""
        self._label = endpoint_label or DEFAULT_ENDPOINT_LABEL
        self.guidance_as_system = guidance_as_system
        self.taostask_ref = taostask_ref

    def sampling(self) -> dict:
        sampling = {
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "repetition_penalty": self.repetition_penalty,
        }
        return {k: v for k, v in sampling.items() if v is not None}

    def provenance(self) -> dict:
        prov = {
            "backend": "openai",
            "endpoint": self.endpoint,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "system_prefix_sha256": self.system_prefix_sha256,
            "guidance_as_system": self.guidance_as_system,
            "taostask_ref": self.taostask_ref,
        }
        # Sampling keys land only when the run sets one, so an all-unset run's
        # provenance stays byte-identical to the pre-sampling shape.
        sampling = self.sampling()
        if any(v is not None for v in sampling.values()):
            prov.update(sampling)
        return prov

    def hash_fields(self) -> dict:
        """Provenance that defines the run, for the resume config hash. The
        taOStask reference is left out: a resumed run may hold a new lease."""
        return {k: v for k, v in self.provenance().items() if k != "taostask_ref"}

    def _scrub(self, text: str) -> str:
        text = text.replace(self.base_url, self.endpoint)
        return text.replace(self._host, self._label) if self._host else text

    async def answer(self, client, user: str, *, system: str | None = None,
                     timeout: float | None = None) -> tuple[str, dict]:
        """One request; errors are re-raised as :class:`ReaderRequestError`
        with the host redacted (httpx messages carry the full URL)."""
        try:
            return await openai_chat(
                client, self.base_url, model=self.model,
                messages=build_messages(user, system_prefix=self.system_prefix, system=system),
                temperature=self.temperature, max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort, headers=self.headers, timeout=timeout,
                top_p=self.top_p, top_k=self.top_k, min_p=self.min_p,
                presence_penalty=self.presence_penalty,
                repetition_penalty=self.repetition_penalty,
            )
        except Exception as exc:
            raise ReaderRequestError(self._scrub(f"{type(exc).__name__}: {exc}")) from None


def _percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default); None when empty."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 2)


#: A repetition loop repeats a 20-token window this many times, or a truncated
#: answer ends in a self-similar tail of at least this many tokens.
REPEAT_NGRAM = 20
REPEAT_MIN_COUNT = 5
REPEAT_TAIL_MIN_TOKENS = 20


def _has_repeating_tail(tokens: list[str], min_tokens: int = REPEAT_TAIL_MIN_TOKENS) -> bool:
    """True when the end of ``tokens`` is a short block repeated at least twice
    and spanning at least ``min_tokens`` tokens."""
    n = len(tokens)
    if n < min_tokens:
        return False
    for period in range(1, min(REPEAT_NGRAM, n // 2) + 1):
        block = tokens[-period:]
        i = n
        while i - period >= 0 and tokens[i - period:i] == block:
            i -= period
        span = n - i
        if span >= min_tokens and span // period >= 2:
            return True
    return False


def is_repetition_loop(text: str, finish_reason: str | None = None) -> bool:
    """Flag a reader answer as a repetition loop.

    True when any 20-token sequence appears five or more times, or when a
    ``finish_reason`` of ``length`` cut off an answer whose tail keeps repeating
    a short block. Synthetic strings are the test surface; this never scores an
    answer, it only counts it.
    """
    tokens = (text or "").split()
    if not tokens:
        return False
    if len(tokens) >= REPEAT_NGRAM:
        counts: dict[tuple, int] = {}
        for i in range(len(tokens) - REPEAT_NGRAM + 1):
            gram = tuple(tokens[i:i + REPEAT_NGRAM])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= REPEAT_MIN_COUNT:
                return True
    if finish_reason == "length" and _has_repeating_tail(tokens):
        return True
    return False


def summarize(answers: list[str], metas: list[dict]) -> dict:
    """Empty-answer and finish_reason=length rates over the reader requests,
    plus p50/p95 of the gateway's upstream ms (only requests that sent the
    header) separately from the client's total wall time, and the repetition
    loop rate."""
    n = len(metas)
    empty = sum(1 for a in answers if not (a or "").strip())
    length = sum(1 for m in metas if m.get("finish_reason") == "length")
    loops = sum(1 for a, m in zip(answers, metas)
                if is_repetition_loop(a, m.get("finish_reason")))
    wall = [m["wall_ms"] for m in metas if m.get("wall_ms") is not None]
    upstream = [m["upstream_ms"] for m in metas if m.get("upstream_ms") is not None]
    return {
        "requests": n,
        "empty_answers": empty,
        "finish_reason_length": length,
        "loop_answers": loops,
        "empty_answer_rate": round(empty / n, 4) if n else 0.0,
        "finish_reason_length_rate": round(length / n, 4) if n else 0.0,
        "loop_rate": round(loops / n, 4) if n else 0.0,
        "wall_ms_p50": _percentile(wall, 0.5),
        "wall_ms_p95": _percentile(wall, 0.95),
        "upstream_ms_n": len(upstream),
        "upstream_ms_p50": _percentile(upstream, 0.5),
        "upstream_ms_p95": _percentile(upstream, 0.95),
    }
