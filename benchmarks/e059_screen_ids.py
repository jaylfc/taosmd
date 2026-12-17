#!/usr/bin/env python3
"""Write the E-059 Stage 0 screen id lists, deterministically.

120 LongMemEval oracle ids stratified by question_type and 120 LoCoMo ids
stratified by category. Allocation is proportional with at least five questions
per stratum where the stratum has that many, and the same seed always writes the
same ids. The runners read these files with --question-ids.

Usage:
    python3 benchmarks/e059_screen_ids.py [--seed 59] [--n 120]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LME = os.path.join(REPO_ROOT, "benchmarks", "data", "longmemeval_oracle.json")
DEFAULT_LOCOMO = os.environ.get(
    "LOCOMO_DATASET",
    os.path.join(REPO_ROOT, "data", "locomo", "data", "locomo10.json"),
)
DEFAULT_SEED = 59
DEFAULT_N = 120
MIN_PER_STRATUM = 5


def locomo_question_id(conv: dict, index: int) -> str:
    """Stable id for a LoCoMo QA row: sample_id and its index in the qa list."""
    return f"{conv.get('sample_id', 'unknown')}:{index}"


def allocate(counts: dict, n: int, minimum: int = MIN_PER_STRATUM) -> dict:
    """Proportional allocation with a floor, capped by each stratum's size.

    Returns an allocation per stratum that sums to ``n`` (or to the total size
    when ``n`` is at least that). Ties break on the stratum name so the result
    depends only on the counts, ``n`` and ``minimum``.

    Refuses ``n`` below the sum of the per-stratum minimums: that allocation is
    infeasible, so fail loud instead of silently drawing strata below the floor.
    """
    total = sum(counts.values())
    floor = minimum * len(counts)
    if n < floor:
        raise ValueError(f"--n {n} is below the per-stratum minimum sum of "
                         f"{floor} ({len(counts)} strata x {minimum}); "
                         "allocation is infeasible")
    if n >= total:
        return dict(counts)
    ideal = {k: n * c / total for k, c in counts.items()}
    alloc = {k: min(c, max(minimum, int(ideal[k]))) for k, c in counts.items()}
    while sum(alloc.values()) > n:
        candidates = [k for k in counts if alloc[k] > minimum and alloc[k] > 0]
        if not candidates:
            candidates = [k for k in counts if alloc[k] > 0]
        k = max(candidates, key=lambda name: (alloc[name] - ideal[name], counts[name], name))
        alloc[k] -= 1
    while sum(alloc.values()) < n:
        candidates = [k for k in counts if alloc[k] < counts[k]]
        k = max(candidates, key=lambda name: (ideal[name] - alloc[name], counts[name], name))
        alloc[k] += 1
    return alloc


def stratified_ids(rows, n: int, seed: int, minimum: int = MIN_PER_STRATUM) -> list[str]:
    """Pick ``n`` ids from ``(id, stratum)`` rows, stratified by stratum.

    Strata are visited in sorted order and drawn with one ``random.Random(seed)``,
    so the same seed and counts give the same list.
    """
    groups: dict[str, list[str]] = {}
    for qid, stratum in rows:
        groups.setdefault(stratum, []).append(qid)
    alloc = allocate({k: len(v) for k, v in groups.items()}, n, minimum)
    rng = random.Random(seed)
    chosen: list[str] = []
    for stratum in sorted(groups):
        ids = sorted(groups[stratum])
        rng.shuffle(ids)
        chosen.extend(ids[:alloc[stratum]])
    return chosen


def longmemeval_rows(dataset: list[dict]) -> list[tuple[str, str]]:
    return [(str(item["question_id"]), str(item.get("question_type", "")))
            for item in dataset if item.get("question_id") is not None]


def locomo_rows(conversations: list[dict]) -> list[tuple[str, str]]:
    rows = []
    for conv in conversations:
        for index, qa in enumerate(conv.get("qa", []) or []):
            if "answer" not in qa:
                continue
            rows.append((locomo_question_id(conv, index), str(qa.get("category", 0))))
    return rows


def _write(path: str, ids: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + "\n")


def _load(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Write the E-059 Stage 0 screen id lists")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n", type=int, default=DEFAULT_N, help="ids per dataset")
    p.add_argument("--longmemeval", default=DEFAULT_LME, help="LongMemEval oracle JSON")
    p.add_argument("--locomo", default=DEFAULT_LOCOMO, help="LoCoMo JSON")
    p.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = p.parse_args(argv)

    lme_rows = longmemeval_rows(_load(args.longmemeval))
    locomo_rows_ = locomo_rows(_load(args.locomo))
    lme_ids = stratified_ids(lme_rows, args.n, args.seed)
    locomo_ids = stratified_ids(locomo_rows_, args.n, args.seed)

    lme_path = os.path.join(args.out_dir, "e059_longmemeval_ids.txt")
    locomo_path = os.path.join(args.out_dir, "e059_locomo_ids.txt")
    _write(lme_path, lme_ids)
    _write(locomo_path, locomo_ids)

    def _strata(rows, ids):
        chosen = set(ids)
        counts = Counter(stratum for qid, stratum in rows if qid in chosen)
        return ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))

    print(f"seed {args.seed}: {len(lme_ids)} LongMemEval ids -> {lme_path}")
    print(f"  strata: {_strata(lme_rows, lme_ids)}")
    print(f"seed {args.seed}: {len(locomo_ids)} LoCoMo ids -> {locomo_path}")
    print(f"  strata: {_strata(locomo_rows_, locomo_ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
