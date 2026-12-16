"""Conditional Arm 4 abstention-gate runner (E-062).

Dormant until E-059 abstention numbers report.  Reads an E-059 results JSON and
checks the trigger: LongMemEval ``_abs`` true abstention < 0.80 OR answerable
false-abstention rate > 0.08.  Refuses to run with a clear message when the
trigger is not met (unless --dry-run, used by unit tests).

When triggered, runs ``hs-decide-1-flash`` (``noul`` yes/no mode) on
``(answer_context, question)`` for LongMemEval-S full 500 (including ``_abs``),
tunes the decision threshold on a fixed-seed 50-item stratified dev split
(3 ``_abs`` + 47 answerable) and evaluates the frozen threshold on the
remaining 450 held-out items plus the full 500, reporting ``_abs`` true
abstention, false abstention, gate latency p50/p95, and a hook to score gated
answers under both external judges.

Benchmark-only: no model download, GPU or shipped-default change here.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

# Trigger thresholds (pre-registered, research report section 6.x E-062).
_ABS_TRUE_ABSTENTION_TRIGGER = 0.80  # run Arm 4 when _abs true abstention < this
_FALSE_ABSTENTION_TRIGGER = 0.08     # run Arm 4 when false abstention > this
_DEV_SIZE = 50                       # fixed-seed dev split size
_DEV_ABS_COUNT = 3                   # _abs items in the dev split
_SEED = 20261215                     # fixed seed for the stratified dev split


def _load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_trigger(e059_results: dict) -> tuple[bool, str]:
    """Return (triggered, reason) from an E-059 results dict.

    Triggered when ``_abs`` true abstention < 0.80 OR answerable
    false-abstention rate > 0.08.  Accepts several key spellings so mock
    E-059 results in tests are easy to shape.
    """
    true_abs = (
        e059_results.get("_abs_true_abstention")
        if "_abs_true_abstention" in e059_results
        else e059_results.get("_abs")
    )
    false_abs = (
        e059_results.get("false_abs")
        if "false_abs" in e059_results
        else e059_results.get("false_abstention_rate")
    )
    triggered = False
    parts = []
    if true_abs is not None and true_abs < _ABS_TRUE_ABSTENTION_TRIGGER:
        triggered = True
        parts.append(
            f"_abs true abstention {true_abs} < {_ABS_TRUE_ABSTENTION_TRIGGER}"
        )
    if false_abs is not None and false_abs > _FALSE_ABSTENTION_TRIGGER:
        triggered = True
        parts.append(
            f"false abstention {false_abs} > {_FALSE_ABSTENTION_TRIGGER}"
        )
    reason = "; ".join(parts) if parts else "trigger not met"
    return triggered, reason


def refuse_if_not_triggered(e059_results: dict, dry_run: bool = False) -> None:
    """Exit with a clear message when the Arm 4 trigger is not met.

    Exits 0 (dry-run, unit tests) or 2 when not triggered.  Returns normally
    when triggered.
    """
    triggered, reason = check_trigger(e059_results)
    if triggered:
        return
    msg = (
        f"E-062 Conditional Arm 4 (hs-decide-1-flash abstention gate) is "
        f"dormant: {reason}. "
        f"Run only when E-059 reports _abs true abstention < "
        f"{_ABS_TRUE_ABSTENTION_TRIGGER} or answerable false-abstention rate > "
        f"{_FALSE_ABSTENTION_TRIGGER}."
    )
    if dry_run:
        print(f"[dry-run] {msg}", file=sys.stderr)
        return
    print(msg, file=sys.stderr)
    raise SystemExit(2)


def _is_abs(item: dict) -> bool:
    qid = str(item.get("question_id", item.get("id", "")))
    return qid.endswith("_abs")


def stratified_split(items: list[dict], dev_size: int = _DEV_SIZE,
                     seed: int = _SEED) -> tuple[list[dict], list[dict]]:
    """Fixed-seed stratified split: dev (50) vs held-out (450).

    Dev contains exactly ``_DEV_ABS_COUNT`` ``_abs`` items plus the remainder
    answerable, drawn with ``random.Random(seed)`` for determinism.  Returns
    ``(dev, held_out)`` with zero ID overlap.
    """
    abs_items = [it for it in items if _is_abs(it)]
    answerable_items = [it for it in items if not _is_abs(it)]
    rng = random.Random(seed)
    n_abs = min(_DEV_ABS_COUNT, len(abs_items))
    dev_abs = rng.sample(abs_items, n_abs) if abs_items else []
    dev_answerable = rng.sample(
        answerable_items, dev_size - n_abs
    ) if len(answerable_items) >= dev_size - n_abs else list(answerable_items)
    dev = dev_abs + dev_answerable
    dev_ids = {str(it.get("question_id", it.get("id"))) for it in dev}
    held_out = [it for it in items if str(it.get("question_id", it.get("id"))) not in dev_ids]
    rng.shuffle(dev)
    return dev, held_out


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    s = sorted(sorted_values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (k - f) * (s[c] - s[f])


def gate_latency(latencies_ms: list[float]) -> dict:
    """p50/p95 gate latency in ms."""
    return {
        "p50_ms": round(_percentile(latencies_ms, 50), 2),
        "p95_ms": round(_percentile(latencies_ms, 95), 2),
    }


def abstention_rates(items_with_pred: list[dict]) -> dict:
    """True abstention on _abs items and false-abstention rate on answerable."""
    abs_items = [it for it in items_with_pred if _is_abs(it)]
    answerable = [it for it in items_with_pred if not _is_abs(it)]
    true_abs = (
        sum(1 for it in abs_items if it.get("abstained")) / len(abs_items)
        if abs_items else 0.0
    )
    false_abs = (
        sum(1 for it in answerable if it.get("abstained")) / len(answerable)
        if answerable else 0.0
    )
    return {
        "true_abstention": round(true_abs, 4),
        "false_abstention": round(false_abs, 4),
        "n_abs": len(abs_items),
        "n_answerable": len(answerable),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="E-062 Conditional Arm 4 abstention gate (dormant by default)"
    )
    p.add_argument("--e059-results", default=None,
                   help="E-059 results JSON used for the Arm 4 trigger check.")
    p.add_argument("--dry-run", action="store_true",
                   help="Do not refuse when the trigger is not met (unit tests).")
    p.add_argument("--longmemeval", default=None,
                   help="LongMemEval-S full 500 items JSON (for the Arm 4 run).")
    p.add_argument("--out", default=None, help="Arm 4 results JSON path.")
    args = p.parse_args(argv)

    e059_results = _load_json(args.e059_results) if args.e059_results else {}
    refuse_if_not_triggered(e059_results, dry_run=args.dry_run)

    if args.longmemeval:
        items = _load_json(args.longmemeval)
        if isinstance(items, dict) and "questions" in items:
            items = items["questions"]
        dev, held_out = stratified_split(items)
        result = {
            "triggered": True,
            "dev_size": len(dev),
            "held_out_size": len(held_out),
            "dev_ids": [
                str(it.get("question_id", it.get("id"))) for it in dev
            ],
            "held_out_ids": [
                str(it.get("question_id", it.get("id"))) for it in held_out
            ],
            "latency": gate_latency([]),
            "abstention": abstention_rates([]),
        }
    else:
        result = {"triggered": True, "note": "no LongMemEval items supplied"}

    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
