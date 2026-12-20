#!/usr/bin/env python3
"""Score the saved answers of a LongMemEval run with an external judge.

A run made with ``longmemeval_runner.py --no-inline-judge`` saves every answer
without judging it, so the reader can keep the GPU to itself. This tool scores
those answers afterwards, one judge per invocation, and writes a NEW file
(never the input):

    python benchmarks/longmemeval_rescore.py RESULTS.json \\
        --rejudge-model qwen3:4b-instruct-2507 [--judge-url URL] \\
        [--judge-protocol strict|official] [--out PATH]

Protocols:

- ``strict`` (default): the runner's own JUDGE_PROMPT and ABSTENTION_JUDGE_PROMPT
  through ``score_answer_llm`` and its verdict parsing, with the runner's gate
  (``needs_judge``): a failed reader call, or an empty or declining answer to a
  non-abstention question, is scored incorrect without a judge call. Scores are
  therefore the ones an inline run with the same judge would give.
- ``official``: needs ``benchmarks/longmemeval_official_judge.py``. That module
  must expose ``PROMPTS`` (name to prompt text, hashed into the provenance) and
  ``async score_answer(client, predicted, gold, question, question_id,
  question_type, *, model, url, timeout) -> bool`` that raises on a failed call.
  Only failed reader calls are gated; every other answer goes to that judge.

Only schema-2 rows (``schema_version`` 2, with ``answer``, ``question_id``,
``gold_answer``, ``question`` and ``question_type``) can be scored; older files
are refused.

The output is the input document plus, per row, ``rejudge[<model>]`` and, at the
top level, ``rejudge[<model>]`` with ``provenance`` (model, Ollama digest when
reported, protocol, prompt sha256, source sha256) and ``summary`` (overall, per
question type, abstention accuracy, false-abstention rate on answerable
questions). The default output name carries the model and protocol, so two
judges over one input give two files.

Resumable: the output is rewritten after every judged row. If a judge call
fails the tool stops with exit 1, and running the same command again continues
with the rows not yet judged. It refuses to resume onto an output made from a
different input, protocol or prompt set.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks import longmemeval_runner as runner  # noqa: E402

OFFICIAL_JUDGE_PATH = Path(__file__).resolve().parent / "longmemeval_official_judge.py"
PROTOCOLS = ("strict", "official")
REQUIRED_ROW_KEYS = ("answer", "question_id", "gold_answer", "question", "question_type")
FALSE_ABSTENTION_DEFINITION = (
    "share of answerable (question_id not ending _abs) questions whose answer is "
    "empty or contains one of longmemeval_runner.IDK_PHRASES"
)


def _die(msg: str) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def default_out_path(src: Path, model: str, protocol: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return Path(src).with_name(f"{Path(src).stem}.rejudge.{safe}.{protocol}.json")


def _load_protocol(protocol: str):
    """Return (prompts, judge) for a protocol; judge(client, row, model, url, timeout)."""
    if protocol == "strict":
        prompts = {"judge": runner.JUDGE_PROMPT, "abstention": runner.ABSTENTION_JUDGE_PROMPT}

        async def judge(client, row, model, url, timeout):
            return await runner.score_answer_llm(
                client, row["answer"], row["gold_answer"], row["question"],
                # No question_type here: the strict judge picks the abstention
                # prompt from the question_id "_abs" suffix, and the rest of its
                # prompt does not depend on the question type.
                question_id=row["question_id"], timeout=timeout,
                raise_on_error=True, model=model, url=url)

        return prompts, judge

    if not OFFICIAL_JUDGE_PATH.exists():
        _die(f"--judge-protocol official needs {OFFICIAL_JUDGE_PATH.name} "
             "(card tsk-oq6frg), which is not in this checkout. Use --judge-protocol strict.")
    spec = importlib.util.spec_from_file_location("longmemeval_official_judge", OFFICIAL_JUDGE_PATH)
    if spec is None or spec.loader is None:
        _die(f"cannot load {OFFICIAL_JUDGE_PATH} as a Python module.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not isinstance(getattr(mod, "PROMPTS", None), dict) or not callable(
            getattr(mod, "score_answer", None)):
        _die(f"{OFFICIAL_JUDGE_PATH.name} must define PROMPTS (dict) and score_answer().")

    async def judge(client, row, model, url, timeout):
        return await mod.score_answer(
            client, row["answer"], row["gold_answer"], row["question"],
            row["question_id"], row["question_type"],
            model=model, url=url, timeout=timeout)

    return dict(mod.PROMPTS), judge


def _gated(row: dict, protocol: str) -> bool:
    """True when the row is scored incorrect without a judge call."""
    answer_error = (row.get("product") or {}).get("answer_error")
    if protocol == "strict":
        return not runner.needs_judge(row["answer"] or "", row["question_id"], answer_error)
    return bool(answer_error)


def _check_rows(rows: list) -> None:
    if not rows:
        _die("the results file has no rows.")
    old = [r.get("idx", n) for n, r in enumerate(rows) if r.get("schema_version") != 2]
    if old:
        _die(f"{len(old)} row(s) are not schema_version 2 (first idx {old[0]}): they come "
             "from a runner that did not save the answer text, so there is nothing to "
             "rejudge. Rerun the questions with the current longmemeval_runner.py.")
    for n, r in enumerate(rows):
        missing = [k for k in REQUIRED_ROW_KEYS if k not in r]
        if missing:
            _die(f"row idx {r.get('idx', n)} lacks {', '.join(missing)}: rerun with the "
                 "current longmemeval_runner.py (it saves question_id and gold_answer).")


async def _digest(client, url: str, model: str) -> str | None:
    """The model digest from Ollama /api/tags, or None when not reported."""
    names = {model} if ":" in model else {model, f"{model}:latest"}
    try:
        resp = await client.get(f"{url}/api/tags", timeout=10)
        if resp.status_code != 200:
            return None
        for m in resp.json().get("models", []):
            if m.get("name") in names or m.get("model") in names:
                return m.get("digest")
    except Exception:
        return None
    return None


def summarize(rows: list, model: str) -> dict:
    n = correct = 0
    by_type: dict = {}
    abs_c = abs_n = 0
    answerable = declined = 0
    pending = 0
    for r in rows:
        v = (r.get("rejudge") or {}).get(model, {}).get("correct")
        if v is None:
            pending += 1
            continue
        n += 1
        correct += int(v)
        t = by_type.setdefault(r["question_type"], {"correct": 0, "total": 0})
        t["total"] += 1
        t["correct"] += int(v)
        if r["question_id"].endswith("_abs"):
            abs_n += 1
            abs_c += int(v)
        else:
            answerable += 1
            declined += int(runner.is_abstention_answer(r["answer"] or ""))
    for t in by_type.values():
        t["accuracy"] = t["correct"] / t["total"] * 100
    return {
        "complete": pending == 0,
        "pending": pending,
        "n": n,
        "correct": correct,
        "accuracy": correct / n * 100 if n else None,
        "by_type": by_type,
        "abstention": {"correct": abs_c, "total": abs_n,
                       "accuracy": abs_c / abs_n * 100 if abs_n else None},
        "false_abstention": {"count": declined, "answerable": answerable,
                             "rate": declined / answerable if answerable else None,
                             "definition": FALSE_ABSTENTION_DEFINITION},
    }


def _write_atomic(path: Path, doc: dict) -> None:
    # A unique temp file in the output's directory, so it can never alias the
    # input (input run.json.tmp with --out run.json must leave the input intact).
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        # mkstemp makes the file 0600; give it the mode a plain open() would.
        umask = os.umask(0)
        os.umask(umask)
        os.fchmod(fd, 0o666 & ~umask)
        with os.fdopen(fd, "w") as f:
            json.dump(doc, f, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


async def rescore(src, *, model: str, url: str | None = None, protocol: str = "strict",
                  out=None, client=None, timeout: float = 120.0) -> int:
    """Judge every saved answer in ``src``. Returns 0 when complete, 1 when a judge
    call failed (progress is kept; rerun to continue). Exits 2 on bad input."""
    if protocol not in PROTOCOLS:
        _die(f"unknown --judge-protocol {protocol!r}")
    src = Path(src)
    url = (url or runner.REMOTE_LLM_URL).rstrip("/")
    out = Path(out) if out else default_out_path(src, model, protocol)
    if out.resolve() == src.resolve():
        _die("--out is the input file; the input is never overwritten.")

    # Load protocol first (validates official judge module exists) before reading input.
    prompts, judge = _load_protocol(protocol)
    prompt_sha = {k: _sha256(v) for k, v in prompts.items()}

    # Read input with clear error on missing/unreadable file.
    try:
        raw = src.read_bytes()
    except OSError as exc:
        _die(f"cannot read input {src} ({type(exc).__name__}): {exc}")
    try:
        source = json.loads(raw)
    except ValueError as exc:
        _die(f"cannot parse input {src} as JSON ({type(exc).__name__}): {exc}")
    results = source.get("results") if isinstance(source, dict) else None
    if not isinstance(results, list):
        _die(f"input {src} has no results list; rerun with the current longmemeval_runner.py.")
    _check_rows(results)
    source_sha = hashlib.sha256(raw).hexdigest()

    # Compute sanitized model name for output path collision detection.
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)

    prev: dict = {}
    if out.exists():
        try:
            doc = json.loads(out.read_text())
        except (OSError, ValueError) as exc:
            _die(f"cannot read the existing output {out} ({type(exc).__name__}); "
                 "pass another --out to start a fresh one.")
        if not isinstance(doc, dict) or not isinstance(doc.get("results"), list):
            _die(f"{out} is not a rescore output; pass another --out.")
        # Find the rejudge entry for this model. Prefer an entry whose key
        # equals the requested model exactly; fall back to a sanitised-name
        # match only when no exact key exists, because sanitised names like
        # a:b and a_b collide on the default output path while provenance
        # stores the original model name.
        rejudge_raw = doc.get("rejudge")
        if not isinstance(rejudge_raw, dict):
            _die(f"{out} holds a malformed rejudge block; pass another --out.")
        rejudge_entries = rejudge_raw
        prev = {}
        exact = rejudge_entries.get(model)
        if exact is not None:
            if not isinstance(exact, dict):
                _die(f"{out} holds a malformed rejudge block; pass another --out.")
            prov = exact.get("provenance")
            if not isinstance(prov, dict):
                _die(f"{out} holds a malformed rejudge block; pass another --out.")
            prev = prov
        else:
            for saved_model, entry in rejudge_entries.items():
                if not isinstance(entry, dict):
                    _die(f"{out} holds a malformed rejudge block; pass another --out.")
                saved_safe = re.sub(r"[^A-Za-z0-9._-]+", "_", saved_model)
                if saved_safe == safe_model:
                    prov = entry.get("provenance")
                    if not isinstance(prov, dict):
                        _die(f"{out} holds a malformed rejudge block; pass another --out.")
                    prev = prov
                    break
        if doc.get("rescore_source", {}).get("sha256") != source_sha:
            _die(f"{out} was made from a different input; pass another --out.")
        if prev and (prev.get("protocol") != protocol or prev.get("prompt_sha256") != prompt_sha):
            _die(f"{out} holds scores from another protocol or prompt set; "
                 "pass another --out.")
        # Refuse if the saved provenance model (original name) differs from requested.
        # Sanitized names like a:b and a_b collide on the default output path, so we
        # compare the original model names stored in provenance.
        saved_model = prev.get("model")
        if saved_model is not None and saved_model != model:
            _die(f"{out} was judged with model {saved_model!r}, but --rejudge-model is "
                 f"{model!r}; models differ. Pass another --out.")
    else:
        doc = dict(source)
        doc["rescore_source"] = {"file": src.name, "sha256": source_sha}
        # The input may itself be a rescore output: drop every rejudge record for
        # the selected model, per row and at the top level, so verdicts are never
        # carried over unchecked. Copies only: the input document is left alone.
        doc["results"] = [dict(r) for r in doc["results"]]
        for r in doc["results"]:
            if isinstance(r.get("rejudge"), dict):
                r["rejudge"] = {k: v for k, v in r["rejudge"].items() if k != model}
        if isinstance(doc.get("rejudge"), dict):
            doc["rejudge"] = {k: v for k, v in doc["rejudge"].items() if k != model}

    own_client = client is None
    if own_client:
        import httpx
        client = httpx.AsyncClient(timeout=timeout)
    try:
        digest = await _digest(client, url, model)
        first_digest = prev.get("digest") if prev else digest
        if first_digest is not None and digest is not None and first_digest != digest:
            _die(f"{out} was judged with {model} digest {first_digest}, but the judge now "
                 f"reports {digest}; verdicts from two builds must not share a file. "
                 "Pass another --out.")
        prov = {
            "model": model,
            # The digest of the first run on this file; digest_current is this run's.
            "digest": first_digest if first_digest is not None else digest,
            "digest_current": digest,
            "protocol": protocol,
            "prompt_sha256": prompt_sha,
            "source_sha256": source_sha,
            "timeout": timeout,
        }
        doc.setdefault("rejudge", {})[model] = {"provenance": prov,
                                                "summary": summarize(doc["results"], model)}
        # Write initial state so a failure on the first row still leaves a resumable file.
        _write_atomic(out, doc)
        rows = doc["results"]
        todo = [r for r in rows if (r.get("rejudge") or {}).get(model, {}).get("correct") is None]
        print(f"Judging {len(todo)} of {len(rows)} rows with {model} ({protocol})")
        failed = None
        for r in todo:
            if _gated(r, protocol):
                verdict = {"correct": False, "judged": False}
            else:
                try:
                    ok = await judge(client, r, model, url, timeout)
                except Exception as exc:  # noqa: BLE001 - any failure stops the run
                    failed = f"row idx {r.get('idx')}: {type(exc).__name__}: {exc}"
                    break
                verdict = {"correct": bool(ok), "judged": True}
            r.setdefault("rejudge", {})[model] = verdict
            doc["rejudge"][model]["summary"] = summarize(rows, model)
            _write_atomic(out, doc)
    finally:
        if own_client:
            await client.aclose()

    s = doc["rejudge"][model]["summary"]
    if failed:
        print(f"ERROR: judge call failed at {failed}. {s['pending']} row(s) still pending; "
              "run the same command again to continue.", file=sys.stderr)
        print(f"  partial results -> {out}")
        return 1
    acc = "n/a" if s["accuracy"] is None else f"{s['accuracy']:.1f}%"
    print(f"  {model}: {s['correct']}/{s['n']} ({acc})")
    for qtype, t in sorted(s["by_type"].items()):
        print(f"    {qtype:30s} {t['correct']:3d}/{t['total']:<3d} ({t['accuracy']:.1f}%)")
    a, fa = s["abstention"], s["false_abstention"]
    if a["total"]:
        print(f"  abstention: {a['correct']}/{a['total']} ({a['accuracy']:.1f}%)")
    if fa["answerable"]:
        print(f"  false abstention on answerable: {fa['count']}/{fa['answerable']} "
              f"({fa['rate']:.1%})")
    print(f"  results -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score saved LongMemEval answers with an external judge.")
    p.add_argument("results", help="Results JSON from longmemeval_runner.py (schema-2 rows).")
    p.add_argument("--rejudge-model", required=True, help="Ollama judge model name.")
    p.add_argument("--judge-url", default=None,
                   help="Ollama base URL for the judge (default: TAOSMD_OLLAMA_URL or localhost).")
    p.add_argument("--judge-protocol", default="strict", choices=PROTOCOLS,
                   help="strict (default): the runner's judge prompts. official: needs "
                        "benchmarks/longmemeval_official_judge.py.")
    p.add_argument("--out", default=None,
                   help="Output path (default: <input>.rejudge.<model>.<protocol>.json).")
    p.add_argument("--timeout", type=float, default=120.0,
                   help="Seconds per judge call (default 120).")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return asyncio.run(rescore(a.results, model=a.rejudge_model, url=a.judge_url,
                               protocol=a.judge_protocol, out=a.out, timeout=a.timeout))


if __name__ == "__main__":
    sys.exit(main())
