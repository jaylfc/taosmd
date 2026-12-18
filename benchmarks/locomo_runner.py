#!/usr/bin/env python3
"""LoCoMo benchmark runner for taosmd.

Ingests each LoCoMo conversation into a fresh VectorMemory, runs retrieval
against every QA, generates answers via Ollama, and scores with F1, BLEU-1,
and an LLM judge. Output mirrors the Mem0 paper convention.

Per-conversation QAs run concurrently (see ``--concurrency``) to cut wall
time; conversations themselves remain sequential so vmem instances do not
fight over the tempdir / embedding model load. Concurrency requires the
Ollama server to be configured with ``OLLAMA_NUM_PARALLEL`` at least as
large as ``--concurrency`` or requests will serialise on the server side.

Pause and resume
----------------
Three flags support checkpointing at conversation granularity:

``--ckpt``
    Enable sidecar checkpointing.  After each conversation's QAs are
    gathered the runner appends a record to ``<out>.ckpt.jsonl`` (fsync'd
    so a kill cannot lose an acknowledged conversation).  A stable config
    hash in the header guards against resuming with different settings.

``--resume``
    Implies ``--ckpt``.  If the sidecar exists, load it, verify the
    config hash (exit 2 on mismatch), and skip conversations already
    recorded without re-ingesting them.  If no sidecar is present, run
    fresh.

``--pause-flag PATH``
    Before each conversation the runner checks whether this file exists.
    If it does it prints a resume hint and exits with code 3 (paused).
    A pause waits for the current conversation's QAs to finish before
    checking; it never interrupts mid-gather.  Default path:
    ``/tmp/taosmd-bench-pause``.

Exit codes: 3 = paused cleanly, 2 = checkpoint config mismatch or other
startup error, 1 = all QAs failed, 0 = success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taosmd.vector_memory import VectorMemory  # noqa: E402
from taosmd.retrieval import retrieve  # noqa: E402
from taosmd.llm_rerank import llm_listwise_rerank  # noqa: E402
from taosmd import api as _api  # noqa: E402
from taosmd.answer_context import answer_context as _answer_context  # noqa: E402
from benchmarks.product_context import (  # noqa: E402
    PRODUCT_AGENT,
    DEFAULT_READER_OVERHEAD,
    PRODUCT_PROMPT,
    PRODUCT_USER_PROMPT,
    check_ingest,
    count_in,
    new_product_dir,
    product_environment,
    require_healthy,
    product_meta as _product_meta,
    reader_ctx_problem,
    refuse,
    release_product_stores,
    resolve_context_mode,
)
from benchmarks import openai_reader  # noqa: E402
from bench_checkpoint import (  # noqa: E402
    append_conversation,
    config_hash,
    load_checkpoint,
    pause_requested,
    write_header,
)

CATEGORY_NAMES = {
    1: "Single-hop (1)",
    2: "Temporal  (2)",
    3: "Multi-hop (3)",
    4: "Open-dom  (4)",
    5: "Adversarial(5)",
}

ANSWER_PROMPT = """You are answering a question using retrieved conversation memory.
Use the context below. For date/time questions, always answer with explicit absolute dates (e.g., "7 May 2023" or "June 2023") — never relative references like "last Saturday", "this month", or "next month". Copy the exact date format used in the conversation.
If the answer is not directly stated but can be reasonably inferred from the context, give your best inference. Only reply "I don't know" if the context is unrelated to the question.
Keep your answer to 1-2 short sentences.

Context:
{context}

Question: {question}
Answer:"""

# Anti-hedge answer prompt — commit-focused variant selected by --anti-hedge-prompt.
# Same {context}/{question} placeholders as ANSWER_PROMPT; swaps the "best
# inference / I don't know" framing for an explicit "commit to a specific answer,
# only say unknown after checking every memory" instruction. Paired with
# --no-think-prefix it targets the temporal-hedging that costs LoCoMo Judge.
ANTI_HEDGE_ANSWER_PROMPT = """You are answering a question using retrieved conversation memory. Answer directly and commit to a specific answer taken from the context. For date and time questions, always give an explicit absolute date (for example "7 May 2023" or "June 2023"), never a relative reference like "last Saturday". Do not say the information is unavailable, unspecified, or not mentioned if any memory below contains it. Reply "unknown" only if you have checked every memory and none contains the answer. Keep your answer to one short sentence.

Context:
{context}

Question: {question}
Answer:"""

# Abstention detector for --empty-retry. An empty/whitespace answer OR a match
# here triggers the one-shot thinking-on rescue. Case-insensitive.
_ABSTENTION_RE = re.compile(
    r"\b(i don'?t know|no (specific )?(information|dates?|details?)|"
    r"not (mentioned|specified|available|stated)|"
    r"cannot (determine|find)|unknown)\b",
    re.IGNORECASE,
)


def _is_abstention(text: str) -> bool:
    """True when an answer is empty/whitespace-only or matches _ABSTENTION_RE."""
    if not text or not text.strip():
        return True
    return _ABSTENTION_RE.search(text) is not None


JUDGE_PROMPT = """You are grading a predicted answer against a reference answer.
Reply with a single token: YES if the predicted answer matches the reference
(same facts, minor wording differences are fine), otherwise NO.

Question: {question}
Reference: {reference}
Predicted: {predicted}

Reply YES or NO only."""

MULTIHOP_PROMPT = """Split this question into 2 or 3 shorter, focused sub-queries that together cover everything needed to answer it. Respond with one sub-query per line. No numbering, no explanation.

Question: {question}"""

# Few-shot exemplars — synthetic (no LoCoMo overlap), one per question category,
# each demonstrating the expected terse-answer format.
FEW_SHOT_EXAMPLES = """Example 1:
Context:
[3:14 pm on 2 March, 2024] [Alex] Started my new job at Stripe last week as a software engineer.
[3:15 pm on 2 March, 2024] [Sam] Congrats! Big move from finance.

Question: What is Alex's current job?
Answer: Software engineer at Stripe.

Example 2:
Context:
[10:22 am on 12 March, 2024] [Bob] Just landed in Tokyo for the conference.
[6:48 pm on 14 March, 2024] [Alice] How was Tokyo?
[6:50 pm on 14 March, 2024] [Bob] Got back yesterday, jet-lagged but inspired.

Question: When did Bob travel to Tokyo?
Answer: 12 March, 2024.

Example 3:
Context:
[8:00 am on 5 January, 2024] [Carol] First day at Stanford grad school today.
[7:30 pm on 5 January, 2024] [Carol] Marine biology classes are intense already.

Question: What is Carol studying and where?
Answer: Marine biology at Stanford.

"""

HYDE_PROMPT = """You are imagining what a relevant memory might look like for the following question. Write a single 1-2 sentence passage that, if found in a conversation log, would directly answer this question. Be concrete with names, dates, and details — invent plausible specifics. Just the passage, no preamble or hedging.

Question: {question}

Hypothetical passage:"""

# Chain-of-Verification (CoVe) — multi-step answer with self-verification.
# Per the original paper (Dhuliawala et al., 2023, arXiv:2309.11495) and
# CoV-RAG follow-ups: draft → plan verification questions → answer them
# independently → produce final answer informed by the verifications.
# We adapt for context-grounded LoCoMo: every step uses the retrieved
# context. Independence between verification answers is preserved by
# isolating each call (no chain-of-thought between verifications).
COVE_PLAN_PROMPT = """Given the draft answer below, write 2-3 short verification questions that test the specific factual claims in the draft. Each question should be answerable independently from the conversation context. No numbering, no commentary, one question per line.

Context:
{context}

Original question: {question}
Draft answer: {draft}

Verification questions:"""

COVE_VERIFY_PROMPT = """Answer this question using ONLY the context. Be concrete and brief (≤ 1 sentence). If the context does not directly support an answer, reply exactly "uncertain".

Context:
{context}

Question: {verify_question}
Answer:"""

COVE_FINAL_PROMPT = """You drafted an answer to a question, then ran verification questions. Use the verification answers to produce a final, corrected answer. If verifications support the draft, keep it. If they contradict it, correct it. If verifications are "uncertain" or conflicting, prefer the most-supported claim.

Original question: {question}
Draft answer: {draft}

Verification Q&A:
{verifications}

Final answer (1-2 short sentences, absolute dates only — never relative):"""

_PUNCT = re.compile(r"[^\w\s]")


def _git_sha() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _tokenize(s: str) -> list[str]:
    return [t for t in _PUNCT.sub(" ", s.lower().strip()).split() if t]


def _f1(pred: str, ref: str) -> float:
    p, r = _tokenize(pred), _tokenize(ref)
    if not p or not r:
        return 0.0
    r_counts: dict[str, int] = {}
    for tok in r:
        r_counts[tok] = r_counts.get(tok, 0) + 1
    overlap = 0
    for tok in p:
        if r_counts.get(tok, 0) > 0:
            overlap += 1
            r_counts[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def _bleu1(pred: str, ref: str) -> float:
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
        smoothie = SmoothingFunction().method1
        return float(sentence_bleu(
            [_tokenize(ref)], _tokenize(pred),
            weights=(1, 0, 0, 0), smoothing_function=smoothie,
        ))
    except Exception:
        p, r = _tokenize(pred), _tokenize(ref)
        if not p or not r:
            return 0.0
        r_counts: dict[str, int] = {}
        for tok in r:
            r_counts[tok] = r_counts.get(tok, 0) + 1
        matches = 0
        for tok in p:
            if r_counts.get(tok, 0) > 0:
                matches += 1
                r_counts[tok] -= 1
        precision = matches / len(p)
        bp = 1.0 if len(p) >= len(r) else pow(2.718281828, 1 - len(r) / max(len(p), 1))
        return precision * bp


async def _ollama_generate(client: httpx.AsyncClient, url: str, model: str,
                           prompt: str, temperature: float = 0.2,
                           thinking_mode: bool = False,
                           no_think_prefix: bool = False,
                           force_empty_think: bool = False,
                           repeat_penalty: float | None = None,
                           num_predict: int | None = None,
                           stop: list[str] | None = None,
                           num_ctx: int | None = None,
                           system: str | None = None) -> str:
    # ``system`` (--guidance-as-system) goes in Ollama's top-level system
    # field; None leaves the payload byte-identical.
    #
    # Four thinking-suppression modes — choose one per generator:
    #
    #   default (no flag): passes think=false in JSON. Works on qwen3.5:9b
    #     (20x speedup, response is the answer only). BROKEN on qwen3:4b /
    #     qwen3:1.7b — Ollama's chat template treats think=false as INVERTED
    #     on those models so the visible response becomes verbose CoT that
    #     never finalises within timeout.
    #
    #   --no-think-prefix: prepends "/no_think\n\n" to the prompt and does
    #     NOT pass think=false. Works on qwen3:4b/1.7b — terse final answer.
    #     Slower than think=false on qwen3.5:9b but still produces a clean
    #     answer; use only when the default is broken on the target model.
    #
    #   --force-empty-think: prepends a *closed empty* reasoning block
    #     "<think>\n\n</think>\n\n" AND passes think=false. The empty block
    #     signals "thinking already complete" directly to the chat template,
    #     which reliably suppresses reasoning where the "/no_think" token is
    #     flaky across Qwen builds; think=false doubles down. This is the
    #     "real" thinking-off --no-think-prefix fails to deliver (the latter
    #     never sets think=false). Fast, like the base think=false path.
    #     Takes precedence over --no-think-prefix if both are set.
    #
    #   --thinking-mode: neither — model emits reasoning in the response.
    #     Slow; tests whether chain-of-thought changes answer quality.
    if force_empty_think:
        payload_prompt = "<think>\n\n</think>\n\n" + prompt
    elif no_think_prefix:
        payload_prompt = "/no_think\n\n" + prompt
    else:
        payload_prompt = prompt
    # Options default to just temperature (byte-identical to legacy runs); the
    # decoding levers below are only injected when their CLI flag is set.
    options: dict = {"temperature": temperature}
    if repeat_penalty is not None:
        options["repeat_penalty"] = repeat_penalty
    if num_predict is not None:
        options["num_predict"] = num_predict
    if stop:
        options["stop"] = stop
    if num_ctx:
        options["num_ctx"] = num_ctx
    payload = {"model": model, "prompt": payload_prompt, "stream": False,
               "options": options}
    if force_empty_think or (not thinking_mode and not no_think_prefix):
        payload["think"] = False
    if system is not None:
        payload["system"] = system
    resp = await client.post(f"{url}/api/generate", json=payload)
    resp.raise_for_status()
    return (resp.json().get("response") or "").strip()


async def _llama_server_generate(client: httpx.AsyncClient, url: str, model: str,
                                 prompt: str, temperature: float = 0.2,
                                 thinking_mode: bool = False,
                                 no_think_prefix: bool = False,
                                 force_empty_think: bool = False,
                                 repeat_penalty: float | None = None,
                                 num_predict: int | None = None,
                                 stop: list[str] | None = None,
                                 system: str | None = None) -> str:
    """OpenAI-compatible generator for llama-server (TurboQuant fork).

    Used when ``--llm-backend llama-server`` is set so Qwen3.6-35B-A3B can
    serve answers via llama.cpp's chat completions endpoint (the model
    doesn't fit in Ollama at this quant on a 12 GB card without TurboQuant
    KV-cache offload). ``thinking_mode`` and ``no_think_prefix`` keep their
    semantics: with ``no_think_prefix`` we prepend ``/no_think`` so the
    chat template can suppress reasoning tokens; with ``thinking_mode`` we
    leave both off and let the generator emit CoT. ``force_empty_think``
    prepends the closed empty reasoning block (precedence over
    ``no_think_prefix``); there is no ``think`` field on this endpoint, so
    the prompt-side block is the suppression signal here. ``system``
    (--guidance-as-system) is sent as a leading system message; None leaves
    the payload byte-identical.
    """
    if force_empty_think:
        payload_prompt = "<think>\n\n</think>\n\n" + prompt
    elif no_think_prefix:
        payload_prompt = "/no_think\n\n" + prompt
    else:
        payload_prompt = prompt
    payload = {
        "model": model,
        "messages": openai_reader.build_messages(payload_prompt, system=system),
        "temperature": temperature,
        "stream": False,
    }
    # Decoding levers map onto the OpenAI-compatible endpoint where the field
    # name is standard (stop, max_tokens); repeat_penalty is a llama.cpp
    # extension that its /v1/chat/completions accepts as a top-level field.
    # Only added when the CLI flag is set — absent -> byte-identical payload.
    if stop:
        payload["stop"] = stop
    if num_predict is not None:
        payload["max_tokens"] = num_predict
    if repeat_penalty is not None:
        payload["repeat_penalty"] = repeat_penalty
    resp = await client.post(f"{url}/v1/chat/completions", json=payload)
    resp.raise_for_status()
    return openai_reader.parse_chat_response(resp.json())[0]


async def _generate(backend: str, client: httpx.AsyncClient, url: str, model: str,
                    prompt: str, temperature: float = 0.2,
                    thinking_mode: bool = False,
                    no_think_prefix: bool = False,
                    force_empty_think: bool = False,
                    repeat_penalty: float | None = None,
                    num_predict: int | None = None,
                    stop: list[str] | None = None,
                    num_ctx: int | None = None,
                    system: str | None = None) -> str:
    """Dispatch a generation call to the configured backend.

    ``backend`` is either ``"ollama"`` (default — POSTs to ``{url}/api/generate``)
    or ``"llama-server"`` (TurboQuant fork — POSTs to ``{url}/v1/chat/completions``).
    Caller supplies the right URL for the chosen backend; the runner picks
    one based on ``args.llm_backend`` plus the matching URL flag.

    ``force_empty_think`` is the empty-reasoning-block thinking-off lever
    (see ``_ollama_generate``); it takes precedence over ``no_think_prefix``.
    ``repeat_penalty`` / ``num_predict`` / ``stop`` are optional decoding levers
    (all None -> untouched backend defaults) forwarded to whichever backend runs.
    ``num_ctx`` sets the Ollama context window for the call (None leaves
    Ollama's default); llama-server's window is fixed by its own ``-c``.
    ``system`` (--guidance-as-system) is sent as a system message; None
    leaves either payload byte-identical. The ``openai`` backend does not
    come through here: product mode calls ``openai_reader`` directly so each
    request's usage is recorded.
    """
    if backend == "llama-server":
        return await _llama_server_generate(
            client, url, model, prompt,
            temperature=temperature,
            thinking_mode=thinking_mode,
            no_think_prefix=no_think_prefix,
            force_empty_think=force_empty_think,
            repeat_penalty=repeat_penalty,
            num_predict=num_predict,
            stop=stop,
            system=system,
        )
    return await _ollama_generate(
        client, url, model, prompt,
        temperature=temperature,
        thinking_mode=thinking_mode,
        no_think_prefix=no_think_prefix,
        force_empty_think=force_empty_think,
        repeat_penalty=repeat_penalty,
        num_predict=num_predict,
         stop=stop,
         num_ctx=num_ctx,
         system=system,
     )


async def count_prompt_tokens(client: httpx.AsyncClient, prompt: str, model: str, ollama_url: str, timeout: float = 30.0) -> int:
    """Count tokens in a prompt using Ollama's tokenizer.

    Tries POST /api/tokenize first (Ollama 0.1.34+). Falls back to
    /api/generate with num_predict=0 and cache_prompt=false to get
    prompt_eval_count without caching the prompt prefix.
    """
    # Try /api/tokenize first
    try:
        resp = await client.post(
            f"{ollama_url}/api/tokenize",
            json={"model": model, "content": prompt},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
    except Exception:
        pass
    # Fallback: /api/generate with num_predict=0, cache_prompt=false
    try:
        resp = await client.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 0, "cache_prompt": False},
            },
            timeout=timeout,
        )
        if resp.status_code == 200:
            return resp.json().get("prompt_eval_count", 0)
    except Exception:
        pass
    return 0


async def _judge(client: httpx.AsyncClient, url: str, model: str,
                 question: str, reference: str, predicted: str,
                 backend: str = "ollama", raise_on_error: bool = False) -> float:
    try:
        reply = await _generate(
            backend, client, url, model,
            JUDGE_PROMPT.format(question=question, reference=reference, predicted=predicted),
            temperature=0.0,
        )
    except Exception:
        if raise_on_error:
            raise  # a failed judge call is not a verdict of 0
        return 0.0
    head = reply.strip().upper().split()
    return 1.0 if head and head[0].startswith("YES") else 0.0


def _session_keys(conversation: dict) -> list[tuple[str, str]]:
    pairs = []
    for key in conversation.keys():
        if not key.startswith("session_") or key.endswith("_date_time"):
            continue
        parts = key.split("_")
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        if not isinstance(conversation.get(key), list):
            continue
        pairs.append((key, conversation.get(f"{key}_date_time", "")))
    pairs.sort(key=lambda kv: int(kv[0].split("_")[1]))
    return pairs


async def _ingest_conversation(
    vmem: VectorMemory, conv: dict, multi_level: bool = False,
    *, emem_edu: bool = False, emem_edu_extract_model: str = "",
    ollama_url: str = "", http_client: "httpx.AsyncClient | None" = None,
    emem_edu_pass2_events: bool = False,
    emem_edu_pass2_model: str = "",
    kg=None,
) -> tuple[int, float, dict[str, dict]]:
    """Ingest conversation turns into vmem.

    Returns (added_count, elapsed_s, turn_index) where turn_index maps a
    sequential turn index (across all sessions) to its metadata dict, for use
    with --adjacent-turns.

    When multi_level=True, also ingests two additional retrieval levels:
      - session_summary entries (Episode-level, ~300-char narrative per session)
      - event_summary entries (Fact-level, structured per-speaker events)
    Both come pre-computed from the LoCoMo dataset — no LLM cost. The vmem's
    RRF fusion at retrieval naturally surfaces whichever level is most
    relevant for a given question. Equivalent to HyperMem's coarse-to-fine
    Topic/Episode/Fact hierarchy without the LLM-driven construction.

    When emem_edu=True, replaces the raw-turn ingest with EMem-style
    Elementary Discourse Unit extraction (one LLM call per session, port of
    arXiv:2511.17208). Each session's turns are decomposed into atomic,
    self-contained EDUs with normalized entities and turn attribution.
    `multi_level` is incompatible with `emem_edu` and is ignored when both
    are set — EDUs replace the turn level rather than augmenting it.
    """
    conversation = conv.get("conversation", conv)
    if emem_edu:
        if not http_client or not ollama_url or not emem_edu_extract_model:
            raise ValueError(
                "emem_edu=True requires http_client, ollama_url, and "
                "emem_edu_extract_model"
            )
        return await _ingest_conversation_edus(
            vmem, conv, http_client=http_client, ollama_url=ollama_url,
            extract_model=emem_edu_extract_model,
            pass2_events=emem_edu_pass2_events,
            pass2_model=emem_edu_pass2_model or emem_edu_extract_model,
            kg=kg,
        )
    t0 = time.time()
    added = 0
    turn_index: dict[str, dict] = {}  # str(global_idx) -> {datetime, text, speaker, dia_id}
    global_idx = 0
    for session_key, dt in _session_keys(conversation):
        for turn in conversation.get(session_key) or []:
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            speaker = turn.get("speaker", "")
            dia_id = turn.get("dia_id", "")
            await vmem.add(
                f"[{speaker}] {text}",
                metadata={
                    "dia_id": dia_id,
                    "session": session_key,
                    "datetime": dt,
                    "speaker": speaker,
                    "turn_idx": global_idx,
                    "level": "turn",
                },
            )
            turn_index[str(global_idx)] = {
                "datetime": dt,
                "text": f"[{speaker}] {text}",
                "speaker": speaker,
                "dia_id": dia_id,
            }
            global_idx += 1
            added += 1

    if multi_level:
        # Episode level — session_summary entries.
        sess_summaries = conv.get("session_summary") or {}
        for key, summary_text in sess_summaries.items():
            if not summary_text:
                continue
            session_id = key.replace("_summary", "")  # e.g. session_1
            dt = conversation.get(f"{session_id}_date_time", "")
            await vmem.add(
                f"[session-summary {session_id}] {summary_text}",
                metadata={
                    "session": session_id,
                    "datetime": dt,
                    "level": "session_summary",
                },
            )
            added += 1

        # Fact level — event_summary entries (per-speaker events).
        event_summaries = conv.get("event_summary") or {}
        for key, events_dict in event_summaries.items():
            if not isinstance(events_dict, dict):
                continue
            session_id = key.replace("events_", "")  # events_session_1 -> session_1
            event_date = events_dict.get("date", "")
            for speaker, events in events_dict.items():
                if speaker == "date" or not events:
                    continue
                if isinstance(events, str):
                    events = [events]
                for event_text in events:
                    if not event_text:
                        continue
                    await vmem.add(
                        f"[event {session_id}] {speaker}: {event_text}",
                        metadata={
                            "session": session_id,
                            "datetime": event_date,
                            "speaker": speaker,
                            "level": "event",
                        },
                    )
                    added += 1

    return added, time.time() - t0, turn_index


async def _ingest_conversation_edus(
    vmem: VectorMemory, conv: dict, *,
    http_client: httpx.AsyncClient, ollama_url: str, extract_model: str,
    pass2_events: bool = False,
    pass2_model: str = "",
    kg=None,
) -> tuple[int, float, dict[str, dict]]:
    """EMem-style EDU ingest path. One LLM call per session.

    Falls back to per-turn EDUs if extraction errors / parses-empty for a
    session — never leaves a session unindexed. Returns (added, elapsed,
    turn_index) with the same shape as the raw-turn path so the caller can
    treat the modes interchangeably; turn_index here maps turn_idx -> turn
    metadata covering all turns from all sessions, used for evidence-recall
    bookkeeping (EDUs with multi-turn attribution still resolve dia_ids
    correctly).

    ``pass2_events``: when True (and ``kg`` is provided), each ingested
    EDU is also lifted into ``{event_type, triples}`` via
    :func:`taosmd.emem_event_lift.lift_edu_to_triples`. Triples are
    written to the supplied KG with ``strict_vocab=True`` so any
    predicate outside ALLOWED_PREDICATES raises rather than silently
    drifting. Adds one LLM call per EDU (~5-15 s on llama3.1:8b at this
    tier) so opt-in only — not the validated production recipe.
    """
    from taosmd.emem_edu import extract_session_edus, format_session_for_extraction
    if pass2_events:
        from taosmd.emem_event_lift import lift_edu_to_triples

    conversation = conv.get("conversation", conv)
    t0 = time.time()
    added = 0
    turn_index: dict[str, dict] = {}
    global_idx = 0

    speakers_seen: list[str] = []
    for session_key, _dt in _session_keys(conversation):
        for turn in conversation.get(session_key) or []:
            sp = turn.get("speaker", "")
            if sp and sp not in speakers_seen:
                speakers_seen.append(sp)

    for session_key, dt in _session_keys(conversation):
        turns = conversation.get(session_key) or []
        if not turns:
            continue

        session_first_idx = global_idx
        local_turn_meta: list[dict] = []
        for turn in turns:
            text = (turn.get("text") or "").strip()
            speaker = turn.get("speaker", "")
            dia_id = turn.get("dia_id", "")
            local_turn_meta.append({
                "text": text, "speaker": speaker, "dia_id": dia_id,
            })
            turn_index[str(global_idx)] = {
                "datetime": dt,
                "text": f"[{speaker}] {text}" if text else "",
                "speaker": speaker,
                "dia_id": dia_id,
            }
            global_idx += 1

        non_empty_turns = [t for t in turns if (t.get("text") or "").strip()]
        if not non_empty_turns:
            continue
        session_text = format_session_for_extraction(non_empty_turns, dt)

        edus: list[dict] = []
        try:
            edus = await extract_session_edus(
                session_text, speakers_seen,
                model=extract_model, ollama_url=ollama_url,
                http_client=http_client,
            )
        except Exception as exc:
            print(
                f"[locomo_runner] EDU extraction failed for {session_key}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

        if not edus:
            for local_i, meta in enumerate(local_turn_meta):
                if not meta["text"]:
                    continue
                edus.append({
                    "edu_text": f"[{meta['speaker']}] {meta['text']}",
                    "source_turn_ids": [local_i + 1],
                })

        for edu in edus:
            edu_text = edu["edu_text"]
            local_turn_ids = edu.get("source_turn_ids") or []
            global_turn_ids: list[int] = []
            primary_dia_id = ""
            primary_speaker = ""
            for ltid in local_turn_ids:
                gidx = session_first_idx + (ltid - 1)
                if str(gidx) in turn_index:
                    global_turn_ids.append(gidx)
                    if not primary_dia_id:
                        primary_dia_id = turn_index[str(gidx)].get("dia_id", "")
                        primary_speaker = turn_index[str(gidx)].get("speaker", "")
            primary_global = global_turn_ids[0] if global_turn_ids else session_first_idx

            await vmem.add(
                edu_text,
                metadata={
                    "dia_id": primary_dia_id,
                    "session": session_key,
                    "datetime": dt,
                    "speaker": primary_speaker,
                    "turn_idx": primary_global,
                    "level": "edu",
                    "source_turn_ids": global_turn_ids,
                },
            )
            added += 1

            # Pass-2: lift this EDU into typed (s, p, o) triples constrained
            # by the closed vocab. Writes go straight into the KG with
            # strict_vocab=True; the lifter has already dropped any
            # invalid-predicate triples, so a ValueError here is signal of
            # a genuine bug (e.g. vocab mutation between calls).
            if pass2_events and kg is not None:
                lift = await lift_edu_to_triples(
                    edu_text,
                    model=pass2_model,
                    ollama_url=ollama_url,
                    http_client=http_client,
                )
                for triple in lift.get("triples", []):
                    try:
                        await kg.add_triple(
                            subject=triple["subject"],
                            predicate=triple["predicate"],
                            obj=triple["object"],
                            source=f"emem_edu:pass2:{session_key}",
                            confidence=0.7,
                            strict_vocab=True,
                        )
                    except ValueError as exc:
                        # strict_vocab rejected — log and move on rather
                        # than fail the whole bench. Indicates either the
                        # vocab needs a new predicate or the lifter's own
                        # vocab filter has a gap.
                        print(
                            f"[locomo_runner] pass-2 triple rejected: "
                            f"{triple!r} ({exc})",
                            file=sys.stderr,
                        )

    return added, time.time() - t0, turn_index


def _build_adjacent_map(
    hits: list[dict], turn_index: dict[str, dict], adjacent_turns: int
) -> dict[str, list[str]]:
    """For each hit, collect text of ±adjacent_turns neighbours.

    Returns a dict mapping turn_idx (as str) to list of neighbour text strings,
    deduplicated across hits.
    """
    if adjacent_turns <= 0 or not turn_index:
        return {}

    max_idx = max(int(k) for k in turn_index)
    seen_indices: set[int] = set()

    # Collect the primary turn indices from hits first so we can exclude them
    # from the neighbour lists (they'll appear in the main context).
    primary_indices: set[int] = set()
    for hit in hits:
        meta = hit.get("metadata", {}) or {}
        idx = meta.get("turn_idx")
        if idx is not None:
            primary_indices.add(int(idx))

    adj_map: dict[str, list[str]] = {}
    for hit in hits:
        meta = hit.get("metadata", {}) or {}
        idx = meta.get("turn_idx")
        if idx is None:
            continue
        idx = int(idx)
        neighbours = []
        for offset in range(-adjacent_turns, adjacent_turns + 1):
            if offset == 0:
                continue
            ni = idx + offset
            if ni < 0 or ni > max_idx:
                continue
            if ni in seen_indices or ni in primary_indices:
                continue
            if str(ni) not in turn_index:
                continue
            neighbours.append(turn_index[str(ni)]["text"])
            seen_indices.add(ni)
        if neighbours:
            adj_map[str(idx)] = neighbours

    return adj_map


# LoCoMo session timestamps look like "1:56 pm on 8 May, 2023". Parse into a
# datetime for chronological sorting + an ISO date for the timeline prefix.
_LOCOMO_DT_FORMATS = (
    "%I:%M %p on %d %B, %Y",   # "1:56 pm on 8 May, 2023"
    "%I:%M %p on %d %B %Y",    # same, no comma
    "%d %B, %Y",               # date-only fallback
    "%d %B %Y",
)


def _parse_locomo_dt(dt: str):
    """Return a datetime for a LoCoMo timestamp string, or None if unparseable.

    Conservative: only the known LoCoMo formats are attempted; anything else
    (empty, summary/event pseudo-dates) returns None so the caller can keep the
    turn's existing rendering rather than guess a date.
    """
    if not dt:
        return None
    s = dt.strip()
    for fmt in _LOCOMO_DT_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _build_context(
    hits: list[dict],
    context_format: str = "plain",
    adjacent_turns_map: dict[str, list[str]] | None = None,
    timeline_format: bool = False,
) -> str:
    if timeline_format:
        return _build_context_timeline(hits, adjacent_turns_map)

    lines = []
    for hit in hits:
        meta = hit.get("metadata", {}) or {}
        dt = meta.get("datetime", "")
        turn_idx = str(meta.get("turn_idx", ""))

        if context_format == "session_date":
            prefix = f"[Session date: {dt}] " if dt else ""
        elif context_format == "both":
            prefix = f"[Session date: {dt}] [{dt}] " if dt else ""
        else:  # plain
            prefix = f"[{dt}] " if dt else ""

        lines.append(f"{prefix}{hit.get('text', '')}")

        # Inject adjacent turns immediately after each hit
        if adjacent_turns_map and turn_idx in adjacent_turns_map:
            for neighbour_text in adjacent_turns_map[turn_idx]:
                lines.append(neighbour_text)

    return "\n".join(lines)


def _build_context_timeline(
    hits: list[dict],
    adjacent_turns_map: dict[str, list[str]] | None = None,
) -> str:
    """Chronological, inline-ISO-date context string (--timeline-format).

    Sorts retrieved hits oldest-to-newest by their parsed timestamp and renders
    each as ``[YYYY-MM-DD] speaker: text``. Hits with no parseable timestamp
    keep their existing (plain) rendering and are placed AFTER the dated block.
    Retrieval is untouched — this only reshapes the {context} string. Adjacent
    turns (which carry no timestamp of their own) are injected immediately after
    their parent hit, exactly as in the plain path.
    """
    dated: list[tuple[datetime, int, dict]] = []
    undated: list[dict] = []
    for order, hit in enumerate(hits):
        meta = hit.get("metadata", {}) or {}
        parsed = _parse_locomo_dt(meta.get("datetime", ""))
        if parsed is None:
            undated.append(hit)
        else:
            # ``order`` keeps the sort stable for hits sharing a timestamp.
            dated.append((parsed, order, hit))
    dated.sort(key=lambda t: (t[0], t[1]))

    lines = ["Memories below are in chronological order."]

    def _emit(hit: dict, iso: str | None) -> None:
        meta = hit.get("metadata", {}) or {}
        turn_idx = str(meta.get("turn_idx", ""))
        text = hit.get("text", "")
        speaker = meta.get("speaker", "")
        if iso is not None:
            # Reshape "[speaker] text" -> "speaker: text" when the speaker is
            # known and prefixes the text; otherwise keep the raw text body.
            body = text
            sp_tag = f"[{speaker}] "
            if speaker and text.startswith(sp_tag):
                body = f"{speaker}: {text[len(sp_tag):]}"
            lines.append(f"[{iso}] {body}")
        else:
            # Undated: keep the plain rendering (raw datetime string prefix).
            dt = meta.get("datetime", "")
            prefix = f"[{dt}] " if dt else ""
            lines.append(f"{prefix}{text}")
        if adjacent_turns_map and turn_idx in adjacent_turns_map:
            for neighbour_text in adjacent_turns_map[turn_idx]:
                lines.append(neighbour_text)

    for parsed, _order, hit in dated:
        _emit(hit, parsed.strftime("%Y-%m-%d"))
    for hit in undated:
        _emit(hit, None)

    return "\n".join(lines)


def _evidence_hits(hits: list[dict], evidence: list[str]) -> int:
    if not evidence:
        return 0
    retrieved = {(h.get("metadata", {}) or {}).get("dia_id") for h in hits}
    retrieved.discard(None)
    return sum(1 for e in evidence if e in retrieved)


def _load_reranker(reranker_choice: str) -> object | None:
    """Return a reranker instance or None, based on --reranker choice."""
    if reranker_choice == "off":
        return None

    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if reranker_choice == "ms-marco":
        from taosmd.cross_encoder import CrossEncoderReranker
        onnx_path = os.path.join(_REPO_ROOT, "models", "cross-encoder-onnx")
        return CrossEncoderReranker(onnx_path=onnx_path)

    if reranker_choice == "bge-v2-m3":
        # CrossEncoderReranker is generic -- it loads any HF cross-encoder via
        # ONNX + AutoTokenizer from the model dir. BGE-v2-m3 is a 568M XLM-R
        # cross-encoder; same input/output shape as ms-marco-MiniLM, just
        # multilingual and stronger. Drop-in.
        from taosmd.cross_encoder import CrossEncoderReranker
        bge_path = os.path.join(_REPO_ROOT, "models", "bge-reranker-v2-m3-onnx")
        _validate_bge_reranker_path(bge_path)
        return CrossEncoderReranker(onnx_path=bge_path)

    raise ValueError(f"Unknown reranker choice: {reranker_choice!r}")


def _validate_bge_reranker_path(bge_path: str) -> None:
    """Validate that the BGE reranker model directory contains model.onnx.

    Raises FileNotFoundError with an export hint if model.onnx is missing.
    Extracted for testability.
    """
    from taosmd.recipes import _reranker_present
    if not _reranker_present(bge_path):
        raise FileNotFoundError(
            f"BGE reranker model not found at {bge_path} (model.onnx missing).\n"
            "Export it with:\n"
            f"  bash scripts/export_reranker_onnx.sh {bge_path}"
        )


def _apply_temporal_recency_boost(
    hits: list[dict], turn_index: dict[str, dict], decay_lambda: float = 0.02
) -> list[dict]:
    """Multiply each hit's score by an exponential recency factor.

    The boost biases retrieval toward later turns within a conversation, on the
    hypothesis that LoCoMo questions disproportionately reference the most
    recent state of an entity (e.g. "what does Alice think about X *now*").

    decay_lambda controls how aggressive the bias is. With turn indices
    spanning ~600 turns and lambda=0.02, the oldest turn's score is multiplied
    by exp(-12) ≈ 6e-6 — effectively dropped — while turns within ~50 of the
    most recent are scored at >0.37 of their original.

    No-op when turn_index is empty (e.g. ingest didn't populate it).
    """
    if not turn_index or not hits:
        return hits
    max_idx = max(int(k) for k in turn_index)
    boosted = []
    for h in hits:
        meta = h.get("metadata", {}) or {}
        idx = meta.get("turn_idx")
        if idx is None:
            boosted.append(h)
            continue
        try:
            idx_int = int(idx)
        except (ValueError, TypeError):
            boosted.append(h)
            continue
        age = max_idx - idx_int
        factor = math.exp(-decay_lambda * age)
        new_h = dict(h)
        new_h["score"] = h.get("score", 0.0) * factor
        new_h["recency_factor"] = round(factor, 4)
        boosted.append(new_h)
    boosted.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    return boosted


async def _decompose_query(
    client: httpx.AsyncClient,
    ollama_url: str,
    question: str,
) -> list[str]:
    """Ask the LLM to split question into 2-3 sub-queries.

    Returns a list of stripped lines. Falls back to [question] on failure or
    if fewer than 2 lines are returned.
    """
    try:
        raw = await _ollama_generate(
            client, ollama_url, "gemma4:e2b",
            MULTIHOP_PROMPT.format(question=question),
            temperature=0.0,
        )
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if len(lines) >= 2:
            return lines
    except Exception as exc:
        # Multihop is a small-utility-model call on Ollama (gemma4:e2b)
        # regardless of the main generator's backend. Surface failure so
        # a misconfigured Ollama URL is visible instead of silently
        # falling through to the original question.
        print(
            f"[locomo_runner] _decompose_query failed (url={ollama_url!r}): "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    return [question]


async def _retrieve(
    strategy: str,
    query: str,
    vmem: VectorMemory,
    top_k: int,
    reranker: object | None = None,
    fusion: str = "boost",
    rerank_top_k: int | None = None,
) -> list[dict]:
    if strategy == "vector-only":
        # fusion: "boost" (default, legacy additive keyword boost) | "rrf"
        # (Reciprocal Rank Fusion across semantic + keyword) | "none" (pure
        # semantic cosine). The fusion logic lives in VectorMemory.search.
        #
        # Coarse-to-fine: ``top_k`` is the candidate POOL fetched from vector
        # search; when a cross-encoder reranker is present it re-scores that
        # pool and NARROWS to ``rerank_top_k`` (the final context size). Without
        # this narrowing the full pool flows into adjacency injection, bloating
        # the generator context — so rerank_top_k must be set when reranking.
        raw = await vmem.search(query, limit=top_k, fusion=fusion)
        hits = [{"text": r["text"], "metadata": r.get("metadata", {}),
                 "score": r.get("similarity", 0.0)} for r in raw]
        if reranker is not None and getattr(reranker, "available", False):
            hits = reranker.rerank(query, hits, rerank_top_k or top_k)
        return hits
    # TODO: wire cross-encoder reranker for strategy="full"; for now reuse retrieve() with vector source only.
    hits = await retrieve(query, strategy="thorough", sources={"vector": vmem},
                          limit=top_k, reranker=reranker, agent_name="locomo_eval")
    return [{"text": h.get("text", ""),
             "metadata": h.get("metadata", {}).get("metadata", h.get("metadata", {})),
             "score": h.get("rrf_score", h.get("source_score", 0.0))} for h in hits]


def _locomo_session_date(session_key: str, dt: str) -> str:
    """ISO form of a LoCoMo session timestamp. Refuses an unreadable one: a
    session with no date would be dated by its ingest time in the context."""
    parsed = _parse_locomo_dt(dt)
    if parsed is None:
        raise ValueError(f"cannot read the date of {session_key}: {dt!r}")
    return parsed.isoformat()


async def _ingest_conversation_product(conv: dict, data_dir: str) -> tuple[int, float, dict]:
    """Ingest one conversation through the normal product ingest path.

    One call per session; every turn carries its session id (the LoCoMo
    session key), its position in the session and the session's own date. The
    speaker is the role. Returns ``(turns_added, elapsed_s, info)`` where
    ``info["evidence"]`` maps a dataset ``dia_id`` to ``(session_id,
    turn_index)`` and ``info["now"]`` is the date of the last session.
    """
    conversation = conv.get("conversation", conv)
    t0 = time.time()
    added = 0
    evidence: dict[str, tuple[str, int]] = {}
    last = None
    for session_key, dt in _session_keys(conversation):
        session_date = _locomo_session_date(session_key, dt)
        last = max(last, session_date) if last else session_date
        rows = []
        for ti, turn in enumerate(conversation.get(session_key) or []):
            text = (turn.get("text") or "").strip()
            if not text:
                continue
            rows.append({
                "role": turn.get("speaker", "") or "unknown",
                "content": text,
                "session_id": session_key,
                "turn_index": ti,
                "session_date": session_date,
            })
            if turn.get("dia_id"):
                evidence[turn["dia_id"]] = (session_key, ti)
        if rows:
            check_ingest(
                await _api.ingest(rows, agent=PRODUCT_AGENT, data_dir=data_dir),
                f"{conv.get('sample_id', 'conversation')} {session_key}",
            )
            added += len(rows)
    return added, time.time() - t0, {"evidence": evidence, "now": last}


async def _process_qa_product(
    qa: dict,
    conv_id: str,
    data_dir: str,
    info: dict,
    client: httpx.AsyncClient,
    gen_url: str,
    model: str,
    *,
    reader_ctx_tokens: int,
    reader_overhead_tokens: int,
    reader_num_ctx: int | None,
    answer_limit: int | None,
    answer_neighbors: int | None,
    llm_backend: str = "ollama",
    thinking_mode: bool = False,
    no_think_prefix: bool = False,
    force_empty_think: bool = False,
    gen_temp: float = 0.2,
    inline_judge: bool = True,
    repeat_penalty: float | None = None,
    num_predict: int | None = None,
    stop: list[str] | None = None,
    guidance_as_system: bool = False,
    reader: openai_reader.ReaderConfig | None = None,
) -> dict | None:
    """Answer one QA from ``taosmd.answer_context`` and nothing else.

    The context is passed whole (no character cut), the guidance text is the
    instruction, and the Ollama window is the evidence budget plus
    ``reader_overhead_tokens`` (guidance, question, answer, template), since
    the budget bounds only the context string. There is no verify pass, as in
    production.

    ``reader`` set means the openai backend: the request goes through
    ``openai_reader`` and its usage lands in the row's ``reader`` block. Only
    the answer content is ever the prediction. ``guidance_as_system`` sends
    the guidance as a system message and the context plus question as the
    user message, on any backend.
    """
    if "answer" not in qa:
        return None
    question = qa["question"]
    reference = str(qa["answer"])
    evidence = qa.get("evidence", []) or []

    opts = {}
    if answer_limit is not None:
        opts["limit"] = answer_limit
    if answer_neighbors is not None:
        opts["neighbors"] = answer_neighbors
    t0 = time.time()
    res = await _answer_context(
        question, agent=PRODUCT_AGENT, data_dir=data_dir,
        budget_tokens=reader_ctx_tokens, now=info.get("now"), **opts,
    )
    retrieval_ms = (time.time() - t0) * 1000.0

    t1 = time.time()
    if guidance_as_system:
        system = res["guidance"]
        prompt = PRODUCT_USER_PROMPT.format(context=res["context"], question=question)
    else:
        system = None
        prompt = PRODUCT_PROMPT.format(guidance=res["guidance"], context=res["context"], question=question)

    # Effective num_ctx for this reader call (Ollama/llama-server only).
    effective_num_ctx = reader_num_ctx if reader_num_ctx is not None else (reader_ctx_tokens + reader_overhead_tokens)

    # Count prompt tokens and check overflow (Ollama/llama-server only). The
    # OpenAI reader manages its own context window and returns prompt_tokens
    # in the response metadata; the Ollama tokenize API does not apply to it.
    overflow = False
    prompt_tokens = 0
    if reader is None:
        prompt_tokens = await count_prompt_tokens(client, prompt, model, gen_url)
        if prompt_tokens > effective_num_ctx:
            overflow = True
            print(f"    [PROMPT OVERFLOW] q={qa.get('question', '')[:50]}: prompt_tokens={prompt_tokens} > num_ctx={effective_num_ctx}, skipping reader", file=sys.stderr)

    reader_meta = None
    predicted = ""
    if not overflow:
        if reader is not None:
            predicted, reader_meta = await reader.answer(client, prompt, system=system)
            prompt_tokens = reader_meta.get("prompt_tokens") or 0
        else:
            # Use num_predict=100 like LME product mode
            predicted = await _generate(
                llm_backend, client, gen_url, model,
                prompt,
                temperature=gen_temp,
                thinking_mode=thinking_mode,
                no_think_prefix=no_think_prefix,
                force_empty_think=force_empty_think,
                repeat_penalty=repeat_penalty,
                num_predict=100,
                stop=stop,
                num_ctx=effective_num_ctx,
                system=system,
            )
    else:
        predicted = ""
    gen_ms = (time.time() - t1) * 1000.0
    judge = (
        await _judge(client, gen_url, model, question, reference, predicted,
                     backend=llm_backend, raise_on_error=True)
        if inline_judge else 0.0
    )
    wanted = {info["evidence"][e] for e in evidence if e in info["evidence"]}
    row = {
        "conversation_id": conv_id,
        "question": question,
        "reference": reference,
        "predicted": predicted,
        "category": int(qa.get("category", 0)),
        "f1": round(_f1(predicted, reference), 4),
        "bleu1": round(_bleu1(predicted, reference), 4),
        "judge": round(judge, 4),
        "retrieval_ms": round(retrieval_ms, 2),
        "gen_ms": round(gen_ms, 2),
        "context_chars": len(res["context"]),
        "evidence_hits": count_in(res["included"], wanted),
        "evidence_dropped": count_in(res["dropped"], wanted),
        "evidence_total": len(evidence),
        "empty_retry_fired": 0,
        "empty_retry_still_empty": 0,
        "product": _product_meta(res),
        "prompt_tokens": prompt_tokens,
        "overflow": overflow,
    }
    if reader_meta is not None:
        row["reader"] = reader_meta
        row["loop"] = openai_reader.is_repetition_loop(
            predicted, reader_meta.get("finish_reason"))
    return row


#: Legacy levers that product mode does not use. Setting one with --context
#: product is refused, so two arms never look different while being one run.
_PRODUCT_INCOMPATIBLE = (
    "full_context", "llm_query_expansion", "multihop_decompose", "hyde", "few_shot",
    "cove", "llm_rerank", "emem_edu", "multi_level_retrieval", "timeline_format",
    "anti_hedge_prompt", "empty_retry",
)


#: Levers the openai backend does not send; refused so a run never looks
#: like it used one.
_OPENAI_INCOMPATIBLE = ("num_predict", "repeat_penalty", "stop", "no_think_prefix",
                        "force_empty_think", "thinking_mode")


class _DefaultStr(str):
    """A parser default that behaves exactly as its string, but lets a check
    tell that the flag was not given (the openai backend needs explicit
    values, not the llama-server and Ollama defaults)."""


class _DefaultInt(int):
    """A parser default that behaves exactly as its int, but lets a check tell
    that --top-k was not given. It doubles as the openai sampling top_k only
    when set, so an unset run keeps its payload and retrieval unchanged."""


def _read_question_ids(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def locomo_question_id(conv_id: str, index: int) -> str:
    """Stable id for a QA row: the conversation's sample_id and its qa index."""
    return f"{conv_id}:{index}"


def select_questions(conversations: list[dict], ids: list[str],
                     all_conversations: list[dict] | None = None):
    """The (conversation, [qa, ...]) pairs for ``ids``, in file order.

    Conversations are ordered by their first listed id and QAs within one by
    their position in the file. Raises ValueError when any id is duplicated,
    absent from the dataset, or -- when ``all_conversations`` is the full
    dataset -- present in it but outside the ``conversations`` slice.
    """
    counts: dict[str, int] = {}
    for qid in ids:
        counts[qid] = counts.get(qid, 0) + 1
    dupes = [qid for qid, c in counts.items() if c > 1]
    if dupes:
        raise ValueError("--question-ids lists duplicate ids: "
                         + ", ".join(dupes[:10])
                         + (" ..." if len(dupes) > 10 else ""))
    order = {qid: pos for pos, qid in enumerate(ids)}
    found: set[str] = set()
    selected = []
    for conv in conversations:
        conv_id = conv.get("sample_id", "unknown")
        chosen = []
        for index, qa in enumerate(conv.get("qa", []) or []):
            qid = locomo_question_id(conv_id, index)
            if qid in order:
                chosen.append((order[qid], qa))
                found.add(qid)
        if chosen:
            chosen.sort(key=lambda pair: pair[0])
            selected.append((chosen[0][0], conv, [qa for _, qa in chosen]))
    missing = [qid for qid in ids if qid not in found]
    if missing:
        if all_conversations is not None:
            full_qids = {
                locomo_question_id(conv.get("sample_id", "unknown"), index)
                for conv in all_conversations
                for index, qa in enumerate(conv.get("qa", []) or [])
            }
            outside = [qid for qid in missing if qid in full_qids]
            not_in_dataset = [qid for qid in missing if qid not in full_qids]
            if outside:
                raise ValueError("--question-ids lists ids outside the "
                                 "--conversations slice: "
                                 + ", ".join(outside[:10])
                                 + (" ..." if len(outside) > 10 else ""))
            if not_in_dataset:
                raise ValueError("--question-ids lists ids not in the dataset: "
                                 + ", ".join(not_in_dataset[:10])
                                 + (" ..." if len(not_in_dataset) > 10 else ""))
        raise ValueError("--question-ids lists ids not in the dataset: "
                         + ", ".join(missing[:10])
                         + (" ..." if len(missing) > 10 else ""))
    selected.sort(key=lambda row: row[0])
    return [(conv, qas) for _, conv, qas in selected]


def _check_reader_args(args, product: bool) -> openai_reader.ReaderConfig | None:
    """Refuse reader flags that would be ignored; build the openai reader."""
    backend = args.llm_backend
    problems = openai_reader.openai_flag_problems(args, backend)
    if getattr(args, "guidance_as_system", False) and not product:
        problems.append("--guidance-as-system needs --context product")
    if backend != "openai":
        refuse(problems)
        return None
    if not product:
        problems.append("--llm-backend openai needs --context product")
    for flag, value in (("--llm-server-url", args.llm_server_url), ("--model", args.model)):
        if not value or isinstance(value, _DefaultStr):
            problems.append(f"--llm-backend openai needs an explicit {flag}")
    if not getattr(args, "no_inline_judge", False):
        problems.append("--llm-backend openai needs --no-inline-judge (judges run separately, "
                        "never on the reader)")
    for name in _OPENAI_INCOMPATIBLE:
        if getattr(args, name, None) not in (None, False):
            problems.append(f"--{name.replace('_', '-')} does not apply with --llm-backend openai")
    reader = None
    if not problems:
        try:
            reader = openai_reader.ReaderConfig(
                base_url=args.llm_server_url, model=args.model, temperature=args.gen_temp,
                max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                api_key_env=args.api_key_env, system_prefix_file=args.system_prefix_file,
                endpoint_label=args.endpoint_label,
                guidance_as_system=bool(args.guidance_as_system),
                taostask_ref=args.taostask_ref,
                top_p=getattr(args, "top_p", None),
                top_k=None if isinstance(getattr(args, "top_k", None), _DefaultInt) else args.top_k,
                min_p=getattr(args, "min_p", None),
                presence_penalty=getattr(args, "presence_penalty", None),
                repetition_penalty=getattr(args, "repetition_penalty", None),
            )
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
    refuse(problems)
    return reader


def _check_product_args(args) -> None:
    problems = reader_ctx_problem(getattr(args, "reader_ctx_tokens", None))
    for name in _PRODUCT_INCOMPATIBLE:
        if getattr(args, name, False):
            problems.append(f"--{name.replace('_', '-')} does not apply with --context product")
    if getattr(args, "adjacent_turns", 0):
        problems.append("--adjacent-turns does not apply (use --answer-neighbors)")
    if getattr(args, "temporal_boost", 0.0):
        problems.append("--temporal-boost does not apply with --context product")
    refuse(problems)


async def _process_qa(
    qa: dict,
    conv_id: str,
    vmem: VectorMemory,
    client: httpx.AsyncClient,
    ollama_url: str,
    model: str,
    top_k: int,
    strategy: str,
    retrieval_top_k: int,
    context_format: str,
    adjacent_turns: int,
    llm_query_expansion: bool,
    reranker: object | None,
    multihop_decompose: bool,
    full_context: bool,
    thinking_mode: bool,
    no_think_prefix: bool,
    temporal_boost: float,
    fusion: str,
    hyde: bool,
    few_shot: bool,
    turn_index: dict[str, dict],
    llm_backend: str = "ollama",
    llama_server_url: str = "",
    expansion_model: str = "",
    cove: bool = False,
    llm_rerank: bool = False,
    llm_rerank_model: str = "llama3.1:8b",
    llm_rerank_top_k: int = 10,
    gen_temp: float = 0.2,
    emem_edu_filter: bool = False,
    emem_edu_filter_model: str = "",
    inline_judge: bool = True,
    repeat_penalty: float | None = None,
    num_predict: int | None = None,
    stop: list[str] | None = None,
    anti_hedge: bool = False,
    empty_retry: bool = False,
    force_empty_think: bool = False,
    timeline_format: bool = False,
) -> dict | None:
    if "answer" not in qa:
        return None
    question = qa["question"]
    reference = str(qa["answer"])
    category = int(qa.get("category", 0))
    evidence = qa.get("evidence", []) or []

    # Resolve which URL the generator and self-judge will hit. Computed once
    # so both the retrieval and full-context branches reach a defined value.
    gen_url = llama_server_url if llm_backend == "llama-server" else ollama_url

    if full_context:
        # Bypass retrieval entirely; pass every turn of the current conversation
        # as context in turn-order. Intended for large-context generators
        # (Qwen3.6-MoE) to measure retrieval vs raw-context.
        hits = [
            {
                "text": meta.get("text", ""),
                "metadata": {
                    "turn_idx": int(idx_str),
                    "datetime": meta.get("datetime", ""),
                    "speaker": meta.get("speaker", ""),
                    "dia_id": meta.get("dia_id", ""),
                },
            }
            for idx_str, meta in sorted(turn_index.items(), key=lambda kv: int(kv[0]))
        ]
        retrieval_ms = 0.0
        adj_map: dict[str, list[str]] = {}
    else:
        # --- optional LLM query expansion ---
        retrieval_query = question
        if llm_query_expansion:
            # expand_query_llm only speaks Ollama's /api/generate. When the
            # main generator runs on llama-server (e.g. TurboQuant), the
            # caller must supply an Ollama-served small model via
            # --expansion-model; otherwise the GGUF name is meaningless to
            # Ollama and the call fails. expansion_model defaults to the
            # main model for back-compat with existing chains.
            exp_model = expansion_model or model
            try:
                from taosmd.query_expansion import expand_query_llm
                expansion = await expand_query_llm(question, llm_url=ollama_url, model=exp_model)
                reformulations = expansion.get("reformulations", [])
                if reformulations:
                    retrieval_query = reformulations[0]
            except Exception as exc:
                # No silent failure — at minimum surface the error so a
                # misconfigured backend (e.g. llama-server generator without
                # --expansion-model) is visible in the bench log instead of
                # quietly running with no expansion.
                print(
                    f"[locomo_runner] expand_query_llm failed (model={exp_model!r} "
                    f"url={ollama_url!r}): {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )

        # --- optional HyDE (Hypothetical Document Embeddings) ---
        # Gao et al. 2022. Ask the generator for a hypothetical 1-2 sentence
        # passage that *would* answer the question; embed THAT instead of the
        # question. Embedding-space match against the corpus is closer than
        # Q-to-A. One extra LLM call (~5s with think=false on 9B). Composes
        # with llm_query_expansion (HyDE replaces retrieval_query whether it
        # was already expanded or not).
        if hyde:
            try:
                hypothetical = await _generate(
                    llm_backend, client, gen_url, model,
                    HYDE_PROMPT.format(question=question),
                    temperature=0.3,
                    thinking_mode=thinking_mode,
                    no_think_prefix=no_think_prefix,
                    force_empty_think=force_empty_think,
                )
                hypothetical = hypothetical.strip()
                if hypothetical:
                    retrieval_query = hypothetical
            except Exception:
                pass  # fall through

        t0 = time.time()

        if multihop_decompose:
            sub_queries = await _decompose_query(client, ollama_url, retrieval_query)
            seen_texts: set[str] = set()
            all_hits: list[dict] = []
            for sq in sub_queries:
                sq_hits = await _retrieve(strategy, sq, vmem, retrieval_top_k, reranker, fusion=fusion, rerank_top_k=top_k)
                for h in sq_hits:
                    t = h.get("text", "")
                    if t not in seen_texts:
                        seen_texts.add(t)
                        all_hits.append(h)
            # Cap at retrieval_top_k, preserving order
            hits = all_hits[:retrieval_top_k]
        else:
            hits = await _retrieve(strategy, retrieval_query, vmem, retrieval_top_k, reranker, fusion=fusion, rerank_top_k=top_k)

        # Optional LLM listwise rerank — runs AFTER the cross-encoder narrows.
        # Single LLM call per QA scores all candidates as a list, returns
        # top-N most relevant. Direct port of Mem0's reranker idea adapted
        # for our local-tier latency budget (listwise instead of pointwise).
        if llm_rerank and hits:
            hits = await llm_listwise_rerank(
                client, ollama_url, llm_rerank_model,
                retrieval_query, hits, top_k=llm_rerank_top_k,
                no_think_prefix=no_think_prefix,
            )

        # Optional temporal-recency boost — re-rank hits with an exponential
        # decay over turn-index age. Applied AFTER retrieval/rerank so the
        # cross-encoder's relevance signal stays the primary axis but
        # break-ties favour later turns.
        if temporal_boost and temporal_boost > 0.0:
            hits = _apply_temporal_recency_boost(hits, turn_index, temporal_boost)

        retrieval_ms = (time.time() - t0) * 1000.0

        # EMem LLM filter — runs AFTER retrieval/rerank, BEFORE adjacent-turn
        # injection. Single LLM call per QA; passes the candidate EDU texts
        # to the filter model and keeps only the relevant subset (preserving
        # original ranking). Empty filter result -> fall back to unfiltered
        # hits (otherwise we'd starve the generator on a filter parse error).
        if emem_edu_filter and hits:
            from taosmd.emem_edu import filter_edus
            candidate_texts = [h.get("text", "") for h in hits]
            kept = await filter_edus(
                question, candidate_texts,
                model=emem_edu_filter_model, ollama_url=ollama_url,
                http_client=client,
            )
            if kept:
                # Preserve the LLM's filter order — that's the rerank signal.
                # Drop duplicates by first occurrence (multiple hits could
                # share text, in pathological cases).
                by_text: dict[str, dict] = {}
                for h in hits:
                    by_text.setdefault(h.get("text", ""), h)
                hits = [by_text[t] for t in kept if t in by_text]

        adj_map = _build_adjacent_map(hits, turn_index, adjacent_turns)

    context = _build_context(hits, context_format=context_format,
                             adjacent_turns_map=adj_map if adj_map else None,
                             timeline_format=timeline_format)

    t1 = time.time()
    retry_fired = False
    retry_still_empty = False
    try:
        template = ANTI_HEDGE_ANSWER_PROMPT if anti_hedge else ANSWER_PROMPT
        answer_prompt = template.format(context=context, question=question)
        if few_shot:
            answer_prompt = FEW_SHOT_EXAMPLES + answer_prompt
        draft = await _generate(
            llm_backend, client, gen_url, model,
            answer_prompt,
            temperature=gen_temp,
            thinking_mode=thinking_mode,
            no_think_prefix=no_think_prefix,
            force_empty_think=force_empty_think,
            repeat_penalty=repeat_penalty,
            num_predict=num_predict,
            stop=stop,
        )
        if cove:
            # Chain-of-Verification: plan verification questions, answer them
            # independently, then produce final answer using the verifications.
            try:
                plan_prompt = COVE_PLAN_PROMPT.format(
                    context=context, question=question, draft=draft,
                )
                plan_raw = await _generate(
                    llm_backend, client, gen_url, model, plan_prompt,
                    temperature=gen_temp,
                    thinking_mode=thinking_mode, no_think_prefix=no_think_prefix,
                    force_empty_think=force_empty_think,
                )
                # parse verification questions: one per line, drop empties
                verify_qs = [
                    q.strip().lstrip("-•0123456789. )")
                    for q in plan_raw.splitlines()
                    if q.strip() and len(q.strip()) > 5
                ][:3]
                if not verify_qs:
                    predicted = draft
                else:
                    # answer each verification independently — no shared
                    # CoT between them, that's the point of CoVe
                    verify_tasks = [
                        _generate(
                            llm_backend, client, gen_url, model,
                            COVE_VERIFY_PROMPT.format(
                                context=context, verify_question=vq,
                            ),
                            temperature=gen_temp,
                            thinking_mode=thinking_mode,
                            no_think_prefix=no_think_prefix,
                            force_empty_think=force_empty_think,
                        )
                        for vq in verify_qs
                    ]
                    verify_answers = await asyncio.gather(*verify_tasks, return_exceptions=True)
                    verifications_text = "\n".join(
                        f"Q: {q}\nA: {a if not isinstance(a, Exception) else 'uncertain'}"
                        for q, a in zip(verify_qs, verify_answers)
                    )
                    final_prompt = COVE_FINAL_PROMPT.format(
                        question=question, draft=draft,
                        verifications=verifications_text,
                    )
                    predicted = await _generate(
                        llm_backend, client, gen_url, model, final_prompt,
                        temperature=gen_temp,
                        thinking_mode=thinking_mode,
                        no_think_prefix=no_think_prefix,
                        force_empty_think=force_empty_think,
                    )
            except Exception:
                # if any verification step fails, fall back to draft
                predicted = draft
        else:
            predicted = draft

        # Asymmetric fallback: --no-think-prefix buys the commit gain but costs
        # a slice of empty/hedged answers. When --empty-retry is set and the
        # answer is empty or matches the abstention regex, re-run the SAME
        # answer prompt ONCE on the reasoning-ON path (thinking_mode=True, and
        # the no-think prefix flipped OFF for this one call) and take that
        # answer instead. Decoding levers are kept identical to the first call.
        if empty_retry and _is_abstention(predicted):
            retry_fired = True
            rescued = await _generate(
                llm_backend, client, gen_url, model,
                answer_prompt,
                temperature=gen_temp,
                thinking_mode=True,
                no_think_prefix=False,
                repeat_penalty=repeat_penalty,
                num_predict=num_predict,
                stop=stop,
            )
            predicted = rescued
            if _is_abstention(predicted):
                retry_still_empty = True
    except Exception:
        # A QA without a real prediction is a FAILED QA, not a 0-scoring row.
        # Swallowing the error here once turned a missing Ollama model into
        # 200 "[generation_error: 404]" predictions that judged 0.000 and
        # looked like a real (terrible) generator. Let _guarded count it as
        # failed_qa; the all-failed exit-1 guard then aborts loudly.
        raise
    gen_ms = (time.time() - t1) * 1000.0

    # Inline self-judge (generator judges its own answer). Off when --no-inline-judge:
    # it's a full extra generation per QA, and our verdicts come from the external
    # dual-judge rescore (locomo_rescore.py), so for probe runs it's wasted cost.
    judge = (
        await _judge(client, gen_url, model, question, reference, predicted, backend=llm_backend)
        if inline_judge else 0.0
    )

    return {
        "conversation_id": conv_id,
        "question": question,
        "reference": reference,
        "predicted": predicted,
        "category": category,
        "f1": round(_f1(predicted, reference), 4),
        "bleu1": round(_bleu1(predicted, reference), 4),
        "judge": round(judge, 4),
        "retrieval_ms": round(retrieval_ms, 2),
        "gen_ms": round(gen_ms, 2),
        "context_chars": len(context),
        "evidence_hits": _evidence_hits(hits, evidence),
        "evidence_total": len(evidence),
        "empty_retry_fired": 1 if retry_fired else 0,
        "empty_retry_still_empty": 1 if retry_still_empty else 0,
    }


def _summary(rows: list[dict]) -> dict:
    if not rows:
        return {
            "count": 0, "f1": 0.0, "bleu1": 0.0, "judge": 0.0, "retrieval_recall": 0.0,
            "mean_latency_ms": 0.0, "p95_latency_ms": 0.0, "mean_context_tokens": 0.0,
        }
    n = len(rows)
    hit_rows = [r for r in rows if r.get("evidence_total", 0) > 0]
    recall = (sum(1 for r in hit_rows if r["evidence_hits"] > 0) / len(hit_rows)) if hit_rows else 0.0

    # Per-row total latency = retrieval + generation (ms). Both fields are
    # present on every row emitted by _process_qa; default to 0.0 for rows
    # loaded from older result files that predate context_chars.
    latencies = sorted(
        r.get("retrieval_ms", 0.0) + r.get("gen_ms", 0.0) for r in rows
    )
    mean_lat = sum(latencies) / n
    # p95: index at floor(0.95 * n) — 0-based into the sorted list, clamped
    # to the last element. With n=1 this is index 0, which is correct.
    p95_idx = min(int(math.floor(0.95 * n)), n - 1)
    p95_lat = latencies[p95_idx]

    # Context token estimate: total context chars / 4 (rough GPT-2-era heuristic,
    # good enough for magnitude comparisons in bench summaries).
    mean_ctx_chars = sum(r.get("context_chars", 0) for r in rows) / n
    mean_ctx_tokens = mean_ctx_chars / 4.0

    return {
        "count": n,
        "f1": round(sum(r["f1"] for r in rows) / n, 4),
        "bleu1": round(sum(r["bleu1"] for r in rows) / n, 4),
        "judge": round(sum(r["judge"] for r in rows) / n, 4),
        "retrieval_recall": round(recall, 4),
        "mean_latency_ms": round(mean_lat, 1),
        "p95_latency_ms": round(p95_lat, 1),
        "mean_context_tokens": round(mean_ctx_tokens, 1),
    }


def _print_checkpoint(results: list[dict], total: int) -> None:
    """Print a compact per-category Judge-score snapshot mid-bench.

    Called from the per-QA progress hook when ``--checkpoint-every`` fires.
    Per-category recall is omitted since the runner only computes that for
    the full result set; we'd duplicate aggregation cost for marginal value.

    Caveat for the reader: at low ``total`` the first-N QAs come from the
    earliest conversations in dataset order, so per-category numbers
    aren't a balanced sample of the whole 1540 — wait until at least
    ~40-50 % before reading SH trend with confidence.
    """
    if not results:
        return
    by_cat, overall = _aggregate(results)
    print(
        f"  [checkpoint @ {total} QAs]  "
        f"Overall judge={overall['judge']:.3f}  f1={overall['f1']:.3f}  "
        f"recall={overall['retrieval_recall']:.2f}",
        flush=True,
    )
    for cat in sorted(by_cat.keys(), key=int):
        s = by_cat[cat]
        label = CATEGORY_NAMES.get(int(cat), f"cat-{cat}")
        recall = "-" if int(cat) == 5 else f"{s['retrieval_recall']:.2f}"
        print(
            f"    {label:<18} n={s['count']:>4}  judge={s['judge']:.3f}  "
            f"f1={s['f1']:.3f}  R@K={recall}",
            flush=True,
        )


def _aggregate(results: list[dict]) -> tuple[dict, dict]:
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(str(r["category"]), []).append(r)
    return {cat: _summary(rows) for cat, rows in by_cat.items()}, _summary(results)


def _print_summary(meta: dict, by_category: dict, overall: dict) -> None:
    sep, dash = "=" * 57, "-" * 57
    print(sep)
    print(f"LoCoMo Benchmark \u2014 taosmd (commit {meta.get('git_sha', 'unknown')})")
    print(sep)
    print(f"Conversations: {meta['conversations']} | Questions: {meta['total_qa']} | "
          f"Model: {meta['model']} | Strategy: {meta['strategy']} | Top-K: {meta['top_k']}")
    print(dash)
    print(f"{'Category':<16} {'Count':>5} {'F1':>7} {'BLEU-1':>8} {'Judge':>8} {'R@K':>8}")
    print(dash)
    for cat in sorted(by_category.keys(), key=int):
        s = by_category[cat]
        label = CATEGORY_NAMES.get(int(cat), f"Cat {cat}")
        recall = "-" if int(cat) == 5 else f"{s['retrieval_recall']:.2f}"
        print(f"{label:<16} {s['count']:>5} {s['f1']:>7.2f} {s['bleu1']:>8.2f} "
              f"{s['judge']:>8.2f} {recall:>8}")
    print(dash)
    print(f"{'Overall':<16} {overall['count']:>5} {overall['f1']:>7.2f} "
          f"{overall['bleu1']:>8.2f} {overall['judge']:>8.2f} "
          f"{overall['retrieval_recall']:>8.2f}")
    print(sep)
    # Three-number performance summary (accuracy / latency / context size).
    # Never collapsed to a single score \u2014 each dimension is independent signal.
    print(
        f"Latency  p50={overall.get('mean_latency_ms', 0.0):.0f} ms  "
        f"p95={overall.get('p95_latency_ms', 0.0):.0f} ms  |  "
        f"Context ~{overall.get('mean_context_tokens', 0.0):.0f} tok/query (mean)"
    )
    print(sep)


async def run(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset).expanduser()
    if not dataset_path.exists():
        print(f"ERROR: dataset not found: {dataset_path}", file=sys.stderr)
        return 2
    all_conversations = json.loads(dataset_path.read_text())
    conversations = all_conversations[: args.conversations]

    forced_questions = None
    if getattr(args, "question_ids", None):
        try:
            ids = _read_question_ids(args.question_ids)
            selected = select_questions(conversations, ids, all_conversations)
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        conversations = [conv for conv, _ in selected]
        forced_questions = [qas for _, qas in selected]

    context_mode = resolve_context_mode(args)
    product = context_mode == "product"
    reader_ctx_tokens = getattr(args, "reader_ctx_tokens", None)
    reader_overhead = getattr(args, "reader_overhead_tokens", None)
    reader_num_ctx = getattr(args, "reader_num_ctx", None)
    if reader_overhead is None:
        if reader_num_ctx is not None:
            if reader_ctx_tokens is not None and reader_num_ctx < reader_ctx_tokens:
                print(
                    f"  ERROR: --reader-num-ctx ({reader_num_ctx}) is less than "
                    f"--reader-ctx-tokens ({reader_ctx_tokens}).",
                    file=sys.stderr,
                )
                return 2
            reader_overhead = reader_num_ctx - (reader_ctx_tokens or 0)
        else:
            reader_overhead = max(DEFAULT_READER_OVERHEAD, math.ceil(0.15 * (reader_ctx_tokens or 0)))
    answer_limit = getattr(args, "answer_limit", None)
    answer_neighbors = getattr(args, "answer_neighbors", None)
    product_env = None
    reader = _check_reader_args(args, product)
    if product and reader is not None:
        # The OpenAI reader owns its context window; no local num_ctx cap is
        # applied and no Ollama tokenize call is made on its behalf.
        print("  NOTE: OpenAI reader manages its own context window; no local num_ctx cap is applied.", file=sys.stderr)
    if product:
        _check_product_args(args)
        # Validate reader_num_ctx budget
        effective_num_ctx = reader_num_ctx if reader_num_ctx is not None else (reader_ctx_tokens + reader_overhead)
        if reader_num_ctx is not None and reader_ctx_tokens + reader_overhead > reader_num_ctx:
            print(
                f"  ERROR: --reader-ctx-tokens ({reader_ctx_tokens}) + --reader-overhead-tokens ({reader_overhead}) "
                f"= {reader_ctx_tokens + reader_overhead} exceeds --reader-num-ctx ({reader_num_ctx}).",
                file=sys.stderr,
            )
            return 2

    if args.category == "all":
        include_cats = {1, 2, 3, 4}
        if args.include_adversarial:
            include_cats.add(5)
    else:
        include_cats = {int(args.category)}

    # Resolve retrieval_top_k: falls back to top_k if not explicitly set.
    retrieval_top_k = args.retrieval_top_k if args.retrieval_top_k is not None else args.top_k

    # Parse --stop "s1|||s2" into a list once; None (flag absent) leaves the
    # backend's default stop behaviour untouched. '|||' is the literal
    # delimiter so newline content inside a stop string survives intact.
    stop_list = args.stop.split("|||") if args.stop else None

    # Initialise reranker once (shared across all QAs).
    try:
        # Product mode retrieves through search (recipe + controls), so the
        # runner's own reranker is never used.
        reranker = None if product else _load_reranker(args.reranker)
    except (FileNotFoundError, NotImplementedError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # --resume implies --ckpt.
    use_ckpt = args.ckpt or args.resume

    # Resolve output path early so we can derive the sidecar path.
    if args.out:
        out_path = Path(args.out)
    else:
        _ts_placeholder = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        _tag = f"_{args.run_id}" if args.run_id else ""
        out_path = (
            Path(os.path.dirname(os.path.abspath(__file__)))
            / "results"
            / f"locomo_{_ts_placeholder}{_tag}.json"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = str(out_path) + ".ckpt.jsonl"

    # Build the run-defining config dict up-front for hashing.
    # Excludes timestamp, git_sha, run_id, failed_qa — those are volatile or
    # unknown at start time.  The final meta dict is assembled later with the
    # same keys plus these excluded fields.
    meta_for_hash: dict = {
        "model": args.model,
        "top_k": int(args.top_k),
        "retrieval_top_k": args.retrieval_top_k if args.retrieval_top_k is not None else args.top_k,
        "llm_backend": args.llm_backend,
        "llm_server_url": (
            args.llm_server_url if args.llm_backend == "llama-server"
            else reader.endpoint if reader is not None else ""
        ),
        "expansion_model": args.expansion_model,
        "context_format": args.context_format,
        "adjacent_turns": args.adjacent_turns,
        "llm_query_expansion": args.llm_query_expansion,
        "reranker": args.reranker,
        "multihop_decompose": args.multihop_decompose,
        "full_context": args.full_context,
        "thinking_mode": args.thinking_mode,
        "temporal_boost": args.temporal_boost,
        "fusion": args.fusion,
        "multi_level_retrieval": args.multi_level_retrieval,
        "hyde": args.hyde,
        "no_think_prefix": args.no_think_prefix,
        "few_shot": args.few_shot,
        "repeat_penalty": args.repeat_penalty,
        "num_predict": args.num_predict,
        "stop": stop_list,
        "anti_hedge_prompt": args.anti_hedge_prompt,
        "empty_retry": args.empty_retry,
        "force_empty_think": args.force_empty_think,
        "timeline_format": args.timeline_format,
        "emem_edu": args.emem_edu,
        "emem_edu_extract_model": args.emem_edu_extract_model if args.emem_edu else "",
        "emem_edu_filter": (args.emem_edu and not args.emem_edu_no_filter),
        "emem_edu_filter_model": (
            (args.emem_edu_filter_model or args.emem_edu_extract_model)
            if args.emem_edu and not args.emem_edu_no_filter else ""
        ),
        "strategy": args.strategy,
        "categories_included": sorted(
            {1, 2, 3, 4} | ({5} if args.include_adversarial else set())
            if args.category == "all"
            else {int(args.category)}
        ),
        "conversations": min(args.conversations, len(conversations)),
        "dataset": str(dataset_path),
        "concurrency": max(1, int(args.concurrency)),
    }
    if product:
        # Only in product mode, so a legacy run's config hash is unchanged.
        meta_for_hash.update({
            "context_mode": "product",
            "reader_ctx_tokens": reader_ctx_tokens,
            "reader_overhead_tokens": reader_overhead,
            "reader_num_ctx": reader_num_ctx,
            "answer_limit": answer_limit,
            "answer_neighbors": answer_neighbors,
        })
    # Reader options enter the hash only when set, so existing runs' config
    # hashes (and their --resume sidecars) are unchanged.
    if reader is not None:
        meta_for_hash["reader"] = reader.hash_fields()
    elif getattr(args, "guidance_as_system", False):
        meta_for_hash["guidance_as_system"] = True
    cfg_hash = config_hash(meta_for_hash)

    results: list[dict] = []
    total_seen = 0
    failed_qa = 0
    done_conv_ids: set[str] = set()

    # Product-mode overflow tracking
    overflow_count = 0
    max_prompt_tokens = 0
    effective_num_ctx = reader_num_ctx if reader_num_ctx is not None else (reader_ctx_tokens + reader_overhead) if product else 0

    # On --resume, try to load the sidecar.
    if args.resume:
        if os.path.exists(sidecar_path):
            try:
                done_conv_ids, loaded_rows = load_checkpoint(sidecar_path, cfg_hash)
            except ValueError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            results.extend(loaded_rows)
            total_seen = len(loaded_rows)
            print(
                f"Resumed from {sidecar_path}: "
                f"{len(done_conv_ids)} conversations, {total_seen} rows loaded.",
                flush=True,
            )
        else:
            print(
                f"No sidecar found at {sidecar_path}: starting fresh run.",
                flush=True,
            )
            # Fall through to write_header below.

    # Write the sidecar header when starting fresh (--ckpt without a loaded
    # sidecar, or --resume with no existing sidecar).
    if use_ckpt and not done_conv_ids:
        write_header(sidecar_path, cfg_hash, str(dataset_path))

    concurrency = max(1, int(args.concurrency))
    sem = asyncio.Semaphore(concurrency)
    progress_lock = asyncio.Lock()

    async def _guarded(
        qa: dict,
        conv_id: str,
        vmem: VectorMemory,
        client: httpx.AsyncClient,
        turn_index: dict[str, dict],
    ) -> dict | None:
        nonlocal total_seen, failed_qa
        async with sem:
            try:
                if product:
                    gen_url = (args.llm_server_url if args.llm_backend in ("llama-server", "openai")
                               else args.ollama_url)
                    outcome = await _process_qa_product(
                        qa, conv_id, vmem, turn_index, client, gen_url, args.model,
                        reader_ctx_tokens=reader_ctx_tokens,
                        reader_overhead_tokens=reader_overhead,
                        reader_num_ctx=reader_num_ctx,
                        answer_limit=answer_limit,
                        answer_neighbors=answer_neighbors,
                        llm_backend=args.llm_backend,
                        thinking_mode=args.thinking_mode,
                        no_think_prefix=args.no_think_prefix,
                        force_empty_think=args.force_empty_think,
                        gen_temp=args.gen_temp,
                        inline_judge=not args.no_inline_judge,
                        repeat_penalty=args.repeat_penalty,
                        num_predict=args.num_predict,
                        stop=stop_list,
                        guidance_as_system=bool(getattr(args, "guidance_as_system", False)),
                        reader=reader,
                    )
                else:
                    outcome = await _process_qa(
                        qa, conv_id, vmem, client,
                        args.ollama_url, args.model, args.top_k, args.strategy,
                        retrieval_top_k=retrieval_top_k,
                        context_format=args.context_format,
                        adjacent_turns=args.adjacent_turns,
                        llm_query_expansion=args.llm_query_expansion,
                        reranker=reranker,
                        multihop_decompose=args.multihop_decompose,
                        full_context=args.full_context,
                        thinking_mode=args.thinking_mode,
                        no_think_prefix=args.no_think_prefix,
                        temporal_boost=args.temporal_boost,
                        fusion=args.fusion,
                        hyde=args.hyde,
                        few_shot=args.few_shot,
                        turn_index=turn_index,
                        llm_backend=args.llm_backend,
                        llama_server_url=args.llm_server_url,
                        cove=args.cove,
                        llm_rerank=args.llm_rerank,
                        llm_rerank_model=args.llm_rerank_model,
                        llm_rerank_top_k=args.llm_rerank_top_k,
                        gen_temp=args.gen_temp,
                        expansion_model=args.expansion_model,
                        emem_edu_filter=(args.emem_edu and not args.emem_edu_no_filter),
                        emem_edu_filter_model=args.emem_edu_filter_model or args.emem_edu_extract_model,
                        inline_judge=not args.no_inline_judge,
                        repeat_penalty=args.repeat_penalty,
                        num_predict=args.num_predict,
                        stop=stop_list,
                        anti_hedge=args.anti_hedge_prompt,
                        empty_retry=args.empty_retry,
                        force_empty_think=args.force_empty_think,
                        timeline_format=args.timeline_format,
                    )
            except Exception as e:
                async with progress_lock:
                    failed_qa += 1
                    print(f"  qa failed: {e!r}", flush=True)
                return None
        if outcome is not None:
            async with progress_lock:
                total_seen += 1
                if total_seen % 25 == 0:
                    print(f"  progress: {total_seen} QAs processed", flush=True)
                # Checkpoint: per-category breakdown every --checkpoint-every
                # QAs. Cheap (just aggregates the in-memory results list)
                # and lets the operator decide to abort early if SH or
                # Overall is trending wrong. Skip if --checkpoint-every is 0.
                if args.checkpoint_every and total_seen % args.checkpoint_every == 0:
                    _print_checkpoint(results + [outcome], total_seen)
        return outcome

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        for conv_index, conv in enumerate(conversations):
            conv_id = conv.get("sample_id", "unknown")

            # Skip conversations already recorded in the sidecar.
            if conv_id in done_conv_ids:
                print(f"[{conv_id}] skipped (already checkpointed)", flush=True)
                continue

            # Check pause flag before doing any expensive work for this conversation.
            if use_ckpt and pause_requested(args.pause_flag):
                n_convs = len(done_conv_ids)
                n_rows = len(results)
                print(
                    f"PAUSED before {conv_id}: {n_convs} conversations / {n_rows} rows "
                    f"checkpointed. Resume with --resume (same --out and config). "
                    f"Remove {args.pause_flag} first."
                )
                return 3

            if product:
                tmp = new_product_dir()
                added, ingest_s, turn_index = await _ingest_conversation_product(conv, tmp)
                if product_env is None:
                    product_env = await product_environment(tmp)
                    print(f"  product environment: {product_env}", flush=True)
                    require_healthy(product_env)
                vmem = tmp  # the data dir; _guarded hands it to _process_qa_product
                print(f"[{conv_id}] ingested {added} turns in {ingest_s:.1f}s (product)", flush=True)
            else:
                tmp = tempfile.mkdtemp(prefix=f"locomo_{conv_id}_")
                vmem = VectorMemory(
                    db_path=os.path.join(tmp, "vmem.db"),
                    qmd_url=args.qmd_url,
                    embed_mode=args.embed_mode,
                    onnx_path=args.onnx_path,
                    binary_quant=args.binary_quant,
                    late_interaction=args.late_interaction,
                    colbert_model=getattr(args, "colbert_model", ""),
                )
                await vmem.init(http_client=client)
                kg = None
                if args.emem_edu and args.emem_edu_pass2_events:
                    from taosmd.knowledge_graph import TemporalKnowledgeGraph
                    kg = TemporalKnowledgeGraph(db_path=os.path.join(tmp, "kg.db"))
                    await kg.init()
                added, ingest_s, turn_index = await _ingest_conversation(
                    vmem, conv, multi_level=args.multi_level_retrieval,
                    emem_edu=args.emem_edu,
                    emem_edu_extract_model=args.emem_edu_extract_model,
                    ollama_url=args.ollama_url,
                    http_client=client,
                    emem_edu_pass2_events=args.emem_edu_pass2_events,
                    emem_edu_pass2_model=args.emem_edu_pass2_model or args.emem_edu_extract_model,
                    kg=kg,
                )
                unit = "EDUs" if args.emem_edu else "turns"
                if kg is not None:
                    kg_stats = await kg.stats()
                    print(
                        f"[{conv_id}] ingested {added} {unit} in {ingest_s:.1f}s  "
                        f"(pass2: {kg_stats['active_triples']} active triples, "
                        f"{kg_stats['entities']} entities)",
                        flush=True,
                    )
                    await kg.close()
                else:
                    print(f"[{conv_id}] ingested {added} {unit} in {ingest_s:.1f}s", flush=True)

            # Pick eligible QAs up-front. --per-conv-limit caps QAs per
            # conversation (for balanced sampling); --limit is the global cap.
            eligible: list[dict] = []
            qa_source = (forced_questions[conv_index] if forced_questions is not None
                         else conv.get("qa", []) or [])
            for qa in qa_source:
                if forced_questions is None:
                    cat = int(qa.get("category", 0))
                    if cat not in include_cats:
                        continue
                    if args.per_conv_limit and len(eligible) >= args.per_conv_limit:
                        break
                    if args.limit and (total_seen + len(eligible)) >= args.limit:
                        break
                eligible.append(qa)

            conv_rows: list[dict] = []
            if eligible:
                tasks = [_guarded(qa, conv_id, vmem, client, turn_index) for qa in eligible]
                gathered = await asyncio.gather(*tasks, return_exceptions=True)
                for outcome in gathered:
                    if isinstance(outcome, Exception) or outcome is None:
                        continue
                    results.append(outcome)
                    conv_rows.append(outcome)
                    # Track product-mode overflow
                    if product:
                        if outcome.get("overflow"):
                            overflow_count += 1
                        pt = outcome.get("prompt_tokens") or 0
                        if pt > max_prompt_tokens:
                            max_prompt_tokens = pt
            if product:
                await release_product_stores(vmem)
            else:
                await vmem.close()

            # Append this conversation to the sidecar after vmem is closed.
            if use_ckpt:
                append_conversation(sidecar_path, conv_id, conv_rows)
                done_conv_ids.add(conv_id)

            if forced_questions is None and args.limit and total_seen >= args.limit:
                break

    by_category, overall = _aggregate(results)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    # Assemble final meta using the already-computed meta_for_hash base plus
    # volatile fields (timestamp, git_sha) and run-time counts.  Shape is
    # identical to before checkpointing was added.
    meta = {
        "run_id": args.run_id or "",
        "timestamp": timestamp,
        "model": meta_for_hash["model"],
        "top_k": meta_for_hash["top_k"],
        "retrieval_top_k": meta_for_hash["retrieval_top_k"],
        "llm_backend": meta_for_hash["llm_backend"],
        "llm_server_url": meta_for_hash["llm_server_url"],
        "expansion_model": meta_for_hash["expansion_model"],
        "context_format": meta_for_hash["context_format"],
        "adjacent_turns": meta_for_hash["adjacent_turns"],
        "llm_query_expansion": meta_for_hash["llm_query_expansion"],
        "reranker": meta_for_hash["reranker"],
        "multihop_decompose": meta_for_hash["multihop_decompose"],
        "full_context": meta_for_hash["full_context"],
        "thinking_mode": meta_for_hash["thinking_mode"],
        "temporal_boost": meta_for_hash["temporal_boost"],
        "fusion": meta_for_hash["fusion"],
        "multi_level_retrieval": meta_for_hash["multi_level_retrieval"],
        "hyde": meta_for_hash["hyde"],
        "no_think_prefix": meta_for_hash["no_think_prefix"],
        "few_shot": meta_for_hash["few_shot"],
        "repeat_penalty": meta_for_hash["repeat_penalty"],
        "num_predict": meta_for_hash["num_predict"],
        "stop": meta_for_hash["stop"],
        "anti_hedge_prompt": meta_for_hash["anti_hedge_prompt"],
        "empty_retry": meta_for_hash["empty_retry"],
        "force_empty_think": meta_for_hash["force_empty_think"],
        "timeline_format": meta_for_hash["timeline_format"],
        "emem_edu": meta_for_hash["emem_edu"],
        "emem_edu_extract_model": meta_for_hash["emem_edu_extract_model"],
        "emem_edu_filter": meta_for_hash["emem_edu_filter"],
        "emem_edu_filter_model": meta_for_hash["emem_edu_filter_model"],
        "strategy": meta_for_hash["strategy"],
        "total_qa": len(results),
        "categories_included": meta_for_hash["categories_included"],
        "conversations": meta_for_hash["conversations"],
        "git_sha": _git_sha(),
        "dataset": meta_for_hash["dataset"],
        "concurrency": meta_for_hash["concurrency"],
        "failed_qa": failed_qa,
    }
    if product:
        meta.update({k: meta_for_hash[k] for k in (
            "context_mode", "reader_ctx_tokens", "reader_overhead_tokens", "reader_num_ctx",
            "answer_limit", "answer_neighbors")})
        meta["product_environment"] = product_env
        meta["overflow_count"] = overflow_count
        meta["max_prompt_tokens"] = max_prompt_tokens
        meta["effective_num_ctx"] = effective_num_ctx
    if reader is not None:
        meta["reader_provenance"] = reader.provenance()
        meta["reader_summary"] = openai_reader.summarize(
            [r.get("predicted", "") for r in results if "reader" in r],
            [r["reader"] for r in results if "reader" in r],
        )
    elif getattr(args, "guidance_as_system", False):
        meta["guidance_as_system"] = True
    if getattr(args, "taostask_ref", None):
        meta["taostask_ref"] = args.taostask_ref

    out_path.write_text(json.dumps(
        {"meta": meta, "by_category": by_category, "overall": overall, "results": results},
        indent=2,
    ))

    # Sidecar served its purpose: remove it to avoid confusion on next run.
    if use_ckpt and os.path.exists(sidecar_path):
        os.unlink(sidecar_path)

    _print_summary(meta, by_category, overall)
    if "reader_summary" in meta:
        rs = meta["reader_summary"]
        print(f"Reader: {rs['requests']} requests, empty answers {rs['empty_answer_rate']:.1%}, "
              f"finish_reason=length {rs['finish_reason_length_rate']:.1%}, "
              f"repetition loops {rs['loop_rate']:.1%}")

    # --empty-retry accounting: how many answers triggered the thinking-on
    # rescue and how many were still empty/abstaining after it. Only printed
    # when the flag actually fired so non-retry runs stay quiet.
    if args.empty_retry:
        retries_fired = sum(r.get("empty_retry_fired", 0) for r in results)
        still_empty = sum(r.get("empty_retry_still_empty", 0) for r in results)
        print(
            f"Empty-retry: {retries_fired} rescues fired "
            f"({still_empty} still empty/abstaining after retry) "
            f"out of {len(results)} answers"
        )

    # Product-mode run summary
    if product:
        print(f"\n{'='*57}")
        print("PRODUCT MODE RUN SUMMARY")
        print(f"{'='*57}")
        print(f"  reader_num_ctx:         {effective_num_ctx}")
        print(f"  overflow questions:     {overflow_count}")
        print(f"  max prompt tokens:      {max_prompt_tokens}")

    print(f"\nwrote {out_path}")

    # A run where every QA errored must not look like a successful 0.000
    # score: the empty results file is indistinguishable from a misconfigured
    # run downstream (rescore tools print a verdict of n=0, chains move on).
    if failed_qa and not results:
        print(
            f"\nERROR: all {failed_qa} QAs failed — results file is empty. "
            "Search the log above for 'qa failed:' to see the underlying error.",
            file=sys.stderr,
        )
        return 1
    if results and failed_qa > len(results):
        print(
            f"\nWARNING: {failed_qa} QAs failed vs {len(results)} succeeded — "
            "results are likely unrepresentative.",
            file=sys.stderr,
        )
    return 0


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DATASET = os.environ.get(
    "LOCOMO_DATASET",
    os.path.join(_REPO_ROOT, "data", "locomo", "data", "locomo10.json"),
)
_DEFAULT_ONNX = os.environ.get(
    "TAOSMD_ONNX_PATH",
    os.path.join(_REPO_ROOT, "models", "minilm-onnx"),
)


def _build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (split out so tests can introspect flags)."""
    p = argparse.ArgumentParser(description="LoCoMo benchmark runner for taosmd")
    p.add_argument("--dataset", default=_DEFAULT_DATASET,
                   help=f"LoCoMo dataset JSON. Env: LOCOMO_DATASET (default: {_DEFAULT_DATASET})")
    p.add_argument("--limit", type=int, default=0, help="Cap total QAs across all conversations (0=all)")
    p.add_argument("--per-conv-limit", type=int, default=0,
                   help="Cap QAs per conversation for balanced sampling (0=all eligible)")
    p.add_argument("--conversations", type=int, default=10)
    p.add_argument("--category", default="all")
    p.add_argument("--include-adversarial", action="store_true")
    p.add_argument("--qmd-url", default="http://localhost:7832")
    p.add_argument("--embed-mode", choices=["qmd", "local", "onnx"], default="onnx",
                   help="Embedding backend. Default onnx (Fedora reference stack).")
    p.add_argument("--onnx-path", default=_DEFAULT_ONNX,
                   help=f"Path to MiniLM ONNX model directory. Env: TAOSMD_ONNX_PATH (default: {_DEFAULT_ONNX})")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--llm-backend", choices=["ollama", "llama-server", "openai"], default="ollama",
                   help="Backend serving the generator (and self-judge). 'ollama' POSTs "
                        "/api/generate; 'llama-server' POSTs /v1/chat/completions on the "
                        "TurboQuant fork (used for Qwen3.6-35B-A3B with CPU-MoE offload). "
                        "'openai' POSTs /v1/chat/completions on any OpenAI-compatible "
                        "gateway (product mode only, with --no-inline-judge), recording "
                        "per-request usage; see --reasoning-effort and --max-tokens.")
    p.add_argument("--llm-server-url", default=_DefaultStr("http://localhost:8085"),
                   help="Base URL of llama-server or the OpenAI-compatible gateway when "
                        "--llm-backend is llama-server or openai (the rescore step still "
                        "hits Ollama via --ollama-url for the external judge). For openai "
                        "the host is redacted in the results (see --endpoint-label).")
    openai_reader.add_cli_flags(p)
    p.add_argument("--expansion-model", default="",
                   help="Ollama model used by --llm-query-expansion. Defaults to --model "
                        "for back-compat. Required when --llm-backend=llama-server, since "
                        "expand_query_llm only speaks Ollama and --model in that case names "
                        "a llama-server-only GGUF.")
    p.add_argument("--model", default=_DefaultStr("qwen3:4b"))
    p.add_argument("--top-k", type=int, default=_DefaultInt(10),
                   help="Retrieval candidate pool (legacy mode). On the openai "
                        "backend it is also the top-level sampling top_k, sent only "
                        "when set; unset leaves both the payload and retrieval "
                        "unchanged.")
    p.add_argument("--question-ids", default=None, metavar="FILE",
                   help="Run exactly the question ids listed in FILE, one per line, "
                        "in file order. An id is '<sample_id>:<qa index>'. "
                        "Bypasses --limit, --per-conv-limit and --category. "
                        "Refuses any id not in the dataset, any id outside the "
                        "--conversations slice, and any duplicate id.")
    p.add_argument("--retrieval-top-k", type=int, default=None,
                   help="Override top-K used in retrieval independently from --top-k. "
                        "If not set, falls back to --top-k. Useful for widening the "
                        "retrieval candidate pool while keeping the scoring metric fixed.")
    p.add_argument("--context-format", choices=["plain", "session_date", "both"],
                   default="plain",
                   help="How each retrieved hit is prefixed in the answer context. "
                        "plain: '[{date}] {text}' (default). "
                        "session_date: '[Session date: {date}] {text}'. "
                        "both: '[Session date: {date}] [{date}] {text}'.")
    p.add_argument("--adjacent-turns", type=int, default=0,
                   help="Include ±N neighbouring turns from the same conversation "
                        "alongside each retrieval hit. Neighbours are deduplicated "
                        "across hits. Default 0 (disabled).")
    p.add_argument("--llm-query-expansion", action="store_true",
                   help="Before retrieval, expand the query via taosmd.query_expansion."
                        "expand_query_llm and use the first reformulation as the "
                        "retrieval query. Default off (uses original question).")
    p.add_argument("--reranker", choices=["ms-marco", "bge-v2-m3", "off"],
                   default="ms-marco",
                   help="Cross-encoder reranker applied after vector retrieval. "
                        "ms-marco: ms-marco-MiniLM-L-6-v2 ONNX (default). "
                        "bge-v2-m3: BAAI/bge-reranker-v2-m3 ONNX (exported via "
                        "scripts/export_reranker_onnx.sh to "
                        "models/bge-reranker-v2-m3-onnx/). "
                        "off: skip reranking (pure vector).")
    p.add_argument("--multihop-decompose", action="store_true",
                   help="Before retrieval, ask an LLM (gemma4:e2b) to split the "
                        "question into 2-3 sub-queries, run retrieval for each, "
                        "then union and dedupe the results up to --retrieval-top-k. "
                        "Falls back to single-query retrieval if decomposition fails "
                        "or returns fewer than 2 lines. Default off.")
    p.add_argument("--full-context", action="store_true",
                   help="Skip retrieval entirely. Feed the full conversation "
                        "(every turn, in order) as context to the generator. "
                        "Use on large-context-window generators (Qwen3.6-MoE, "
                        "long-context builds) to measure retrieval vs. raw-context "
                        "performance. --retrieval-top-k, --adjacent-turns, "
                        "--llm-query-expansion, and --multihop-decompose are "
                        "ignored when this flag is set.")
    p.add_argument("--thinking-mode", action="store_true",
                   help="Enable reasoning-mode on the generator (do not pass "
                        "think=false). For Qwen3/3.5/3.6 this lets the model "
                        "emit hidden reasoning tokens before the answer. "
                        "Slow — expect ~150s per call vs ~5s with thinking "
                        "off — but useful to test whether chain-of-thought "
                        "improves answer quality. Default off.")
    p.add_argument("--temporal-boost", type=float, default=0.0,
                   metavar="LAMBDA",
                   help="Apply exponential recency decay to retrieval scores "
                        "after vector + cross-encoder ranking. LAMBDA is the "
                        "decay rate per turn-index age (0.0 disables, 0.02 "
                        "down-weights the oldest turn in a 600-turn convo by "
                        "~6e-6, 0.005 by ~0.05). Default 0.0.")
    p.add_argument("--fusion", choices=["boost", "rrf", "bm25_rrf", "bm25_lemma_rrf", "mem0_additive", "none"], default="boost",
                   help="Vector + keyword fusion mode (vector-only strategy):\n"
                        "  boost: legacy additive keyword boost (0.3 * overlap, our "
                        "current default in the matrix runs).\n"
                        "  rrf: Reciprocal Rank Fusion across semantic + keyword "
                        "ranked lists (the 2026 LoCoMo recipe — already implemented "
                        "in VectorMemory.search but never invoked from the bench).\n"
                        "  none: pure semantic cosine (MemPalace-equivalent).")
    p.add_argument("--multi-level-retrieval", action="store_true",
                   help="Ingest three levels into vmem instead of one: raw turns "
                        "(default), session_summary entries (Episode-level, "
                        "narrative summaries pre-computed in the LoCoMo dataset), "
                        "and event_summary entries (Fact-level, per-speaker events). "
                        "RRF fusion at retrieval naturally surfaces the most "
                        "relevant level. HyperMem-inspired (arxiv:2604.08256) "
                        "but reuses LoCoMo's pre-computed summaries — zero LLM "
                        "ingest cost.")
    p.add_argument("--hyde", action="store_true",
                   help="HyDE (Hypothetical Document Embeddings, Gao et al. 2022). "
                        "Before retrieval, ask the generator to write a 1-2 "
                        "sentence hypothetical answer with concrete details. "
                        "Embed THAT instead of the question — embedding-space "
                        "match against the corpus is closer than Q-to-A. One "
                        "extra LLM call per question (~5s with think=false on "
                        "9B). Composes with --llm-query-expansion (HyDE wins "
                        "if both are set).")
    p.add_argument("--no-think-prefix", action="store_true",
                   help="Prepend '/no_think\\n\\n' to every generator prompt and "
                        "DO NOT pass think=false in the JSON. Workaround for "
                        "Ollama qwen3:4b / qwen3:1.7b where think=false has "
                        "INVERTED semantics (keeps thinking enabled, response "
                        "becomes verbose CoT). For those models, /no_think "
                        "prefix is the real off-switch. Slightly slower than "
                        "think=false on qwen3.5:9b — only set when default "
                        "is broken on the target model.")
    p.add_argument("--few-shot", action="store_true",
                   help="Prepend 3 synthetic example QA pairs (one per "
                        "category — single-hop, temporal, multi-hop) before "
                        "the actual context+question, demonstrating the "
                        "expected terse-answer format. Examples are "
                        "synthetic (no LoCoMo overlap, no test-set leakage). "
                        "~250 token prompt tax per QA. Known to lift small "
                        "instruction-tuned models +0.02-0.04 on factual QA.")
    p.add_argument("--cove", action="store_true",
                   help="Chain-of-Verification on the answer step. Generator "
                        "drafts an answer → plans 2-3 verification questions → "
                        "answers them independently → produces final verified "
                        "answer. Adds 4 LLM calls per QA (3-4× wall-clock). "
                        "Direct attack on hallucination/wrong-fact errors. "
                        "Per Dhuliawala et al. arXiv:2309.11495.")
    p.add_argument("--llm-rerank", action="store_true",
                   help="LLM listwise rerank on top of the cross-encoder. "
                        "Single LLM call per QA scores all candidates "
                        "together, returns the top-N. Adapted from Mem0's "
                        "reranker for our local-tier latency budget. "
                        "Adds ~1 LLM call per QA (~5 s on llama3.1:8b).")
    p.add_argument("--llm-rerank-model", default="llama3.1:8b",
                   help="Model used for the LLM listwise rerank step. "
                        "Default llama3.1:8b (good balance of speed and "
                        "instruction-following on the rerank task).")
    p.add_argument("--llm-rerank-top-k", type=int, default=10,
                   help="Number of candidates to keep after the LLM listwise "
                        "rerank. Default 10. Set lower for tighter context.")
    p.add_argument("--gen-temp", type=float, default=0.2,
                   help="Generator sampling temperature (passed to ollama "
                        "options.temperature for the answer step and any "
                        "CoVe verification calls). Default 0.2 — the value "
                        "every prior LoCoMo cell ran at; sweep 0.0 / 0.5 / "
                        "0.8 to test sampling sensitivity.")
    p.add_argument("--repeat-penalty", type=float, default=None,
                   metavar="FLOAT",
                   help="Ollama options.repeat_penalty on the answer step. "
                        "Default unset — leaves the backend default untouched "
                        "(byte-identical to legacy runs). 1.0 disables the "
                        "penalty entirely; use to stop the generator dropping "
                        "into hedged/repetitive refusals. Also forwarded to "
                        "llama-server as a top-level repeat_penalty field.")
    p.add_argument("--num-predict", type=int, default=None,
                   metavar="INT",
                   help="Ollama options.num_predict — cap the generated token "
                        "count on the answer step. Default unset (unbounded / "
                        "current behaviour). Forwarded to llama-server as "
                        "max_tokens. Note: on the --empty-retry thinking-on "
                        "rescue this cap also bounds the reasoning tokens, so a "
                        "very small value can truncate a rescued answer.")
    p.add_argument("--stop", default=None,
                   metavar='"s1|||s2"',
                   help="Ollama options.stop (and llama-server stop). Split on "
                        "the literal delimiter '|||' into a list of stop "
                        "strings. '|||' is used instead of newline so a stop "
                        "sequence can itself contain newlines. Default unset "
                        "(no explicit stop sequences).")
    p.add_argument("--anti-hedge-prompt", action="store_true",
                   help="Replace the answer prompt with the commit-focused "
                        "anti-hedge template: 'commit to a specific answer "
                        "from the context, give absolute dates, only say "
                        "unknown after checking every memory.' Targets the "
                        "temporal-hedging failure mode that costs LoCoMo "
                        "Judge under --no-think-prefix. Default off (uses the "
                        "standard best-inference template).")
    p.add_argument("--empty-retry", action="store_true",
                   help="After generating an answer, if it is empty/"
                        "whitespace-only or matches the abstention regex, "
                        "re-run the SAME question ONCE on the reasoning-ON "
                        "path (thinking mode on, no-think prefix flipped off "
                        "for that one call) and take the second answer. "
                        "Asymmetric fallback: --no-think-prefix for the "
                        "commit gain, think-on rescue for the refusals. "
                        "Prints a fired/still-empty counter at the end. "
                        "Default off.")
    p.add_argument("--force-empty-think", action="store_true",
                   help="Suppress reasoning by prepending a CLOSED EMPTY "
                        "thinking block '<think>\\n\\n</think>\\n\\n' to the "
                        "generator prompt AND passing think=false. The empty "
                        "block signals 'thinking already complete' to the chat "
                        "template — reliable where the flaky '/no_think' token "
                        "is not — and think=false doubles down. Unlike "
                        "--no-think-prefix (which never sets think=false), this "
                        "forces thinking off BOTH ways, so it is fast like the "
                        "base path. Takes precedence over --no-think-prefix if "
                        "both are set. Applies to the generator (draft/HyDE/"
                        "CoVe), not the self-judge. Default off.")
    p.add_argument("--timeline-format", action="store_true",
                   help="Reformat the retrieved context as a chronological "
                        "timeline: sort hits oldest-to-newest by their parsed "
                        "timestamp, render each as '[YYYY-MM-DD] speaker: text', "
                        "and prepend one line 'Memories below are in "
                        "chronological order.'. Hits with no parseable timestamp "
                        "keep their plain rendering and are placed after the "
                        "dated ones. Retrieval is unchanged — only the context "
                        "string formatting. Targets Temporal + MultiHop. "
                        "Default off.")
    p.add_argument("--emem-edu", action="store_true",
                   help="EMem-style EDU ingest (arXiv:2511.17208, vector-only "
                        "variant). Replaces raw-turn ingest with one LLM call "
                        "per session that decomposes turns into atomic, "
                        "self-contained Elementary Discourse Units with "
                        "normalized entities and turn attribution. EDUs are "
                        "stored at level='edu' in vmem; existing dense + "
                        "fusion + reranker paths apply unchanged. Adds an "
                        "LLM filter call per QA (see --emem-edu-no-filter to "
                        "disable). Incompatible with --multi-level-retrieval.")
    p.add_argument("--emem-edu-extract-model", default="llama3.1:8b",
                   help="Model for per-session EDU extraction. Default "
                        "llama3.1:8b (fast, clean JSON, no think-mode "
                        "quirk). Must be served by the Ollama URL.")
    p.add_argument("--emem-edu-filter-model", default="",
                   help="Model for the per-QA EDU filter step. Defaults to "
                        "--emem-edu-extract-model. Set explicitly when "
                        "running extraction on a different tier than filter.")
    p.add_argument("--emem-edu-no-filter", action="store_true",
                   help="Run the EMem-EDU ingest path but SKIP the LLM "
                        "filter step at retrieval time. Useful for A/B-ing "
                        "EDU storage alone vs EDU+filter, since the filter "
                        "is one extra LLM call per QA (~5-15s).")
    p.add_argument("--emem-edu-pass2-events", action="store_true",
                   help="Pass-2 typed event lift on top of EMem-EDU ingest. "
                        "After each EDU is stored, makes one LLM call to lift "
                        "the EDU into (subject, predicate, object) triples "
                        "constrained by the closed vocab in "
                        "taosmd.predicate_vocab. Triples land in a per-conv "
                        "transient KG (kg.db in the tempdir). Opt-in: pass-1 "
                        "is the validated production recipe for retrieval, "
                        "pass-2 populates the structured-KG side which "
                        "LoCoMo doesn't measure but production agents query. "
                        "Adds ~5-15 s LLM cost per EDU.")
    p.add_argument("--emem-edu-pass2-model", default="",
                   help="Model for the pass-2 event lift. Defaults to "
                        "--emem-edu-extract-model. Set explicitly to use a "
                        "different model for pass-2 than pass-1 extraction.")
    p.add_argument("--strategy", choices=["vector-only", "full"], default="vector-only")
    p.add_argument("--context", choices=["legacy", "product"], default=None,
                   help="'legacy' (default; or env TAOSMD_CONTEXT_MODE) builds the "
                        "context the runner always built. 'product' ingests each "
                        "conversation through taosmd.ingest and builds the context "
                        "only with taosmd.answer_context: no character cut, the "
                        "guidance text is the instruction, no verify pass. Needs "
                        "--reader-ctx-tokens.")
    p.add_argument("--reader-ctx-tokens", type=int, default=None,
                   help="Evidence budget in tokens: passed as budget_tokens to "
                        "answer_context (the most the context string may take). The "
                        "Ollama num_ctx is this plus --reader-overhead-tokens. "
                        "Required with --context product.")
    p.add_argument("--reader-overhead-tokens", type=int, default=None,
                   help="Product mode: tokens added to --reader-ctx-tokens for the "
                        "guidance, question, answer and template when sizing num_ctx "
                        "(default 1536).")
    p.add_argument("--reader-num-ctx", type=int, default=None,
                   help="Product mode: exact Ollama num_ctx window for the reader. When set, "
                        "--reader-ctx-tokens + --reader-overhead-tokens must not exceed this value. "
                        "When absent, the overhead defaults to max(1536, ceil(0.15 * reader_ctx_tokens)).")
    p.add_argument("--answer-limit", type=int, default=None,
                   help="Product mode: hits fetched per question (default: the product default).")
    p.add_argument("--answer-neighbors", type=int, default=None,
                   help="Product mode: neighbouring turns either side of each hit "
                        "(default: the product default).")
    p.add_argument("--out", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--concurrency", type=int, default=3,
        help=("Max parallel QAs per conversation. Requires OLLAMA_NUM_PARALLEL "
              ">= N on the Ollama server. Default 3; use 1 for sequential."),
    )
    p.add_argument(
        "--timeout", type=float, default=120.0,
        help="HTTP timeout for Ollama calls in seconds. Default 120 (was 60 — "
             "bumped after observing p95 latency of 52s under concurrency=3).",
    )
    p.add_argument(
        "--checkpoint-every", type=int, default=0,
        help=(
            "Print a per-category Judge-score snapshot every N QAs. "
            "0 (default) disables. Useful for early-abort decisions on "
            "long full-1540 runs: a value of 100 yields ~15 checkpoints "
            "and lets you pull the plug if SH or Overall is trending "
            "wrong. Caveat: QAs come out in conversation order so the "
            "first N aren't a balanced sample of the whole set — wait "
            "until at least 40-50%% before reading SH trend with "
            "confidence."
        ),
    )
    p.add_argument(
        "--no-inline-judge", action="store_true",
        help=(
            "Skip the inline self-judge (generator judging its own answer) — a "
            "full extra generation per QA. Verdicts come from the external "
            "dual-judge rescore (locomo_rescore.py) anyway, so this ~halves "
            "probe run time. Inline 'judge' field is recorded as 0.0."
        ),
    )
    p.add_argument(
        "--binary-quant", action="store_true",
        help=(
            "Score first-stage vector retrieval by sign-bit Hamming similarity "
            "instead of full-precision cosine (VectorMemory.binary_quant). "
            "Recall-neutral footprint/speed option; combine with a wide "
            "--retrieval-top-k + --reranker for coarse-to-fine retrieval."
        ),
    )
    p.add_argument(
        "--late-interaction", action="store_true",
        help=(
            "Score retrieval by MiniLM token-level MaxSim (ColBERT-style late "
            "interaction) instead of pooled cosine. Experimental, opt-in."
        ),
    )
    p.add_argument(
        "--colbert-model", default="", dest="colbert_model",
        help=(
            "HuggingFace model name (or local path) for a proper ColBERT model to "
            "use via sentence-transformers. When set, implies --late-interaction and "
            "--embed-mode local. Example: answerdotai/answerai-colbert-small-v1"
        ),
    )
    # Pause / resume checkpointing flags.
    p.add_argument(
        "--ckpt", action="store_true", default=False,
        help=(
            "Enable conversation-level sidecar checkpointing. After each "
            "conversation's QAs are gathered the runner appends a record to "
            "<out>.ckpt.jsonl (fsync'd). A config hash in the header prevents "
            "silently resuming with different settings."
        ),
    )
    p.add_argument(
        "--resume", action="store_true", default=False,
        help=(
            "Implies --ckpt. Load the sidecar if present, verify the config "
            "hash (exit 2 on mismatch), and skip already-completed conversations "
            "without re-ingesting them. If no sidecar exists, runs fresh."
        ),
    )
    p.add_argument(
        "--pause-flag", default="/tmp/taosmd-bench-pause", dest="pause_flag",
        help=(
            "Path to a flag file that triggers a clean pause between conversations. "
            "When this file exists the runner prints a resume hint and exits 3. "
            "Default: /tmp/taosmd-bench-pause"
        ),
    )
    return p


def _parse_args() -> argparse.Namespace:
    return _build_parser().parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(run(_parse_args())))
