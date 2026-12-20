#!/usr/bin/env python3
"""E-059 latency tie-break: run the six tied Qwen4 combos and report p50.

The registered timer is the single reader HTTP call, send to last byte. Both
runners already save it per question as ``wall_ms`` in the row's reader block
(``openai_reader.openai_chat``), so this file only orders the runs and reads
the rows back.

    python3 benchmarks/e059_latency.py run --ids DIR --out DIR --taostask-ref REF
    python3 benchmarks/e059_latency.py summary --out DIR

One question, one combo, one runner process at a time. Combo order rotates per
question and is reversed in every second block of six questions. The rotation
puts each combo first equally often; the reversal matters because combos with
the same reasoning effort share a prompt prefix, so in a fixed cyclic order
one of each pair would nearly always find the prefix cache warm. To keep the
cache out of every timing, an unrelated untimed request goes out before each
run, so the engine no longer holds the previous prompt, and a run whose reply
reports reused prompt tokens (or does not report them at all) is not accepted.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from benchmarks import openai_reader  # noqa: E402

PER_DATASET = 30
#: Prompt tokens a timed run may take from the cache: room for the chat
#: template's fixed opening, far below any shared guidance or context.
MAX_CACHED_TOKENS = 32
ID_FILES = (("lme", "e059_longmemeval_ids.txt"),
            ("locomo", "e059_locomo_ids_1540set.txt"))

#: The tied set of the second E-059 amendment, with the Stage 0 settings:
#: effort, temperature, top_p, top_k, min_p, presence, repetition, max_tokens.
COMBOS = {
    "low-vendor": ("low", "1.0", "0.95", "20", "0", "0.0", "1.0", "8192"),
    "high-vendor": ("high", "1.0", "0.95", "20", "0", "0.0", "1.0", "16384"),
    "high-t0": ("high", "0.0", "0.95", "20", "0", "0.0", "1.0", "16384"),
    "low-t0": ("low", "0.0", "0.95", "20", "0", "0.0", "1.0", "8192"),
    "off-t0": ("off", "0.0", "0.8", "20", "0", "1.5", "1.0", "512"),
    "xhigh-t0": ("xhigh", "0.0", "0.95", "20", "0", "0.0", "1.0", "16384"),
}
_SAMPLING_FLAGS = ("--reasoning-effort", "--gen-temp", "--top-p", "--top-k", "--min-p",
                   "--presence-penalty", "--repetition-penalty", "--max-tokens")


def combo_order(i: int) -> list[str]:
    """Combo order for question ``i``: rotated, reversed in odd blocks of six."""
    names = list(COMBOS)
    k = i % len(names)
    order = names[k:] + names[:k]
    return order[::-1] if (i // len(names)) % 2 else order


def load_questions(ids_dir: str | Path) -> list[tuple[str, str]]:
    """``(dataset, question id)``: the first 30 ids of each screen file."""
    out = []
    for dataset, name in ID_FILES:
        path = Path(ids_dir) / name
        ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(ids) < PER_DATASET:
            raise ValueError(f"{path} lists {len(ids)} ids, need {PER_DATASET}")
        out += [(dataset, qid) for qid in ids[:PER_DATASET]]
    return out


def plan(questions: list[tuple[str, str]]) -> list[tuple[int, str, str, str]]:
    """Every timed run in order: ``(question index, dataset, id, combo)``."""
    return [(i, ds, qid, combo) for i, (ds, qid) in enumerate(questions)
            for combo in combo_order(i)]


def command(dataset: str, combo: str, ids_file: Path, out: Path, *,
            gateway: str, model: str, taostask_ref: str) -> list[str]:
    """The runner call, with the arguments Stage 0 used for this combo."""
    if dataset == "lme":
        head = ["benchmarks/longmemeval_runner.py", "--llm", "--reader-timeout", "1800"]
    else:
        head = ["benchmarks/locomo_runner.py", "--timeout", "1800"]
    sampling = [x for pair in zip(_SAMPLING_FLAGS, COMBOS[combo]) for x in pair]
    return [sys.executable, *head, "--context", "product", "--reader-ctx-tokens", "32768",
            "--llm-backend", "openai", "--llm-server-url", gateway, "--model", model,
            "--guidance-as-system", "--endpoint-label", "taos-gateway",
            "--taostask-ref", taostask_ref, *sampling, "--no-inline-judge",
            "--question-ids", str(ids_file), "--out", str(out)]


def reader_meta(path: Path) -> dict | None:
    """The reader block of a one-question results file; None when the file is
    missing, unreadable, or its reader call was not timed."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc["results"]
        if len(rows) != 1:
            return None
        row = rows[0]
        meta = row.get("reader") or (row.get("product") or {}).get("reader")
        return meta if isinstance(meta["wall_ms"], (int, float)) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def clear_prompt(gateway: str, model: str) -> None:
    """Send a short unrelated request so the engine drops the last prompt."""
    body = {"model": model, "max_tokens": 1, "temperature": 0.0, "stream": False,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": f"{uuid.uuid4().hex} Reply with ok."}]}
    req = urllib.request.Request(
        f"{gateway.rstrip('/')}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        resp.read()


def cache_problem(meta: dict) -> str | None:
    """Why a timing cannot be used, or None when the prompt was read in full."""
    cached = meta.get("cached_tokens")
    if cached is None:
        return "the server did not report cached_tokens"
    if cached > MAX_CACHED_TOKENS:
        return f"{cached} prompt tokens came from the cache (limit {MAX_CACHED_TOKENS})"
    return None


def timed_meta(path: Path) -> dict | None:
    """The reader block of an accepted timed run."""
    meta = reader_meta(path)
    return meta if meta is not None and cache_problem(meta) is None else None


def result_path(out: Path, i: int, dataset: str, combo: str) -> Path:
    return out / f"q{i:02d}_{dataset}_{combo}.json"


def _run_one(target: Path, dataset: str, qid: str, combo: str, args, *,
             timed: bool = True) -> str | None:
    """Run one question; returns the problem, or None when it succeeded.

    ``target`` appears only once its timing is accepted.
    """
    ids_file = target.with_suffix(".id.txt")
    ids_file.write_text(qid + "\n", encoding="utf-8")
    partial = target.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    cmd = command(dataset, combo, ids_file, partial, gateway=args.gateway,
                  model=args.model, taostask_ref=args.taostask_ref)
    try:
        clear_prompt(args.gateway, args.model)
    except OSError as exc:
        return f"the request before the run failed: {type(exc).__name__}: {exc}"
    with open(target.with_suffix(".log"), "w", encoding="utf-8") as log:
        rc = subprocess.run(cmd, cwd=_REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    meta = reader_meta(partial)
    if rc != 0 or meta is None:
        return f"runner exit {rc}, no usable timing; see {target.with_suffix('.log').name}"
    if timed and (problem := cache_problem(meta)):
        return problem
    os.replace(partial, target)
    return None


def run(args) -> int:
    try:
        questions = load_questions(args.ids)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.limit is not None:
        questions = (questions[:(args.limit + 1) // 2]
                     + questions[PER_DATASET:PER_DATASET + args.limit // 2])
    steps = plan(questions)
    if args.dry_run:
        for i, ds, qid, combo in steps:
            print(f"q{i:02d} {ds} {qid} {combo}")
        return 0
    out = Path(args.out)
    warm = out / "warmup"
    warm.mkdir(parents=True, exist_ok=True)
    todo = [s for s in steps if timed_meta(result_path(out, s[0], s[1], s[3])) is None]
    if not todo:
        print("nothing to do: every run is already timed")
        return 0
    ds, qid = questions[0]
    for combo in COMBOS:  # untimed: kept out of the summary
        if problem := _run_one(warm / f"{combo}.json", ds, qid, combo, args, timed=False):
            print(f"ERROR: warm-up failed for {combo}: {problem}", file=sys.stderr)
            return 1
    failed, t0 = 0, time.monotonic()
    for n, (i, ds, qid, combo) in enumerate(todo, 1):
        target = result_path(out, i, ds, combo)
        problem = _run_one(target, ds, qid, combo, args)
        failed += problem is not None
        left = (time.monotonic() - t0) / n * (len(todo) - n) / 60
        note = f"REJECTED, {problem}" if problem else f"{reader_meta(target)['wall_ms']:.0f} ms"
        print(f"[{n}/{len(todo)}] q{i:02d} {ds} {combo}: {note} (about {left:.0f} min left)",
              flush=True)
    if failed:
        print(f"ERROR: {failed} runs rejected; run the same command again to retry them",
              file=sys.stderr)
        return 1
    return 0


def summary(args) -> int:
    expected = 2 * PER_DATASET
    out = Path(args.out)
    rows, short = [], []
    for combo in COMBOS:
        metas = [m for p in sorted(out.glob(f"q[0-9][0-9]_*_{combo}.json"))
                 if (m := timed_meta(p)) is not None]
        if len(metas) != expected:
            short.append(f"{combo} {len(metas)}/{expected}")
        wall = [m["wall_ms"] for m in metas]

        def mean(key, metas=metas):
            vals = [m[key] for m in metas if m.get(key) is not None]
            return round(sum(vals) / len(vals), 1) if vals else None

        queue = [m["queue_wait_ms"] for m in metas if m.get("queue_wait_ms") is not None]
        rows.append({"combo": combo, "n": len(metas),
                     "p50_ms": openai_reader._percentile(wall, 0.5),
                     "p95_ms": openai_reader._percentile(wall, 0.95),
                     "mean_prompt_tokens": mean("prompt_tokens"),
                     "max_cached_tokens": max((m["cached_tokens"] for m in metas), default=None),
                     "mean_completion_tokens": mean("completion_tokens"),
                     "max_queue_wait_ms": max(queue, default=None)})
    rows.sort(key=lambda r: (r["p50_ms"] is None, r["p50_ms"]))
    keys = list(rows[0])
    print("\t".join(keys))
    for r in rows:
        print("\t".join("-" if r[k] is None else str(r[k]) for k in keys))
    if short:
        print("ERROR: incomplete, no combo may be selected: " + ", ".join(short),
              file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="E-059 latency tie-break over the six tied combos")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every question with every combo, one at a time")
    r.add_argument("--ids", required=True, metavar="DIR", help="directory of the screen id files")
    r.add_argument("--out", required=True, metavar="DIR")
    r.add_argument("--taostask-ref", required=True, metavar="REF",
                   help="taOStask lease or job id the run holds")
    r.add_argument("--gateway", default="http://127.0.0.1:30180")
    r.add_argument("--model", default="qwen4")
    r.add_argument("--limit", type=int, default=None, metavar="N",
                   help="pipeline check: only N questions, split over both datasets")
    r.add_argument("--dry-run", action="store_true", help="print the planned runs and stop")
    s = sub.add_parser("summary", help="p50 and p95 per combo; exit 2 when any run is missing")
    s.add_argument("--out", required=True, metavar="DIR")
    args = p.parse_args(argv)
    return run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    sys.exit(main())
