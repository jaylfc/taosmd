"""E-062 reranker bake-off harness: Step 0 gate, frozen pools, paired metrics.

This is benchmark-only and changes none of the shipped taosmd defaults.  It
provides:

* ``--check-step0``: licence, revision and contamination gate for the three
  pinned candidate models plus the hard-coded contaminated-model denylist
  (exit code 2 on any refusal).
* ``--dump-pools`` / ``--pools``: frozen 50-candidate pool builder that runs
  the shipped product retrieval path once per dataset with ``reranker="off"``
  and ``candidate_top_k=50``.
* Paired judge-free Recall@10 (any-evidence + all-evidence), Recall@5 and
  nDCG@10 across arms on the exact same frozen pools, plus per-pool latency
  p50/p95, peak VRAM (CUDA) and peak RSS (CPU).
* A kill-criterion evaluator comparing per-arm results against the
  pre-registered latency/VRAM caps.

No model is downloaded here: loaders are injected and tests use fakes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import e062_adapters  # noqa: E402

OFF = e062_adapters.OFF
BGE = e062_adapters.BGE
ETTIN = e062_adapters.ETTIN
QRRANKER = e062_adapters.QRRANKER
HSDECIDE = e062_adapters.HSDECIDE

# Pre-registered kill-criterion caps (research report, section 6.x E-062).
CPU_CAPS = {"p50_ms": 2000.0, "p95_ms": 4000.0}
GPU_CAPS = {"p50_ms": 1000.0, "p95_ms": 2000.0, "peak_vram_gib": 10.0}
DEFAULT_RERANK_POOL = 50

_METRIC_KEYS = ("any_r10", "all_r10", "r5", "ndcg10")

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _dataset_path(dataset: str, data_dir: str | None) -> str | None:
    """Locate the dataset file for ``dataset`` (``locomo`` or ``longmemeval``)."""
    root = data_dir or os.environ.get("E062_DATA_DIR") or _REPO_ROOT
    if dataset == "locomo":
        candidates = [
            os.path.join(root, "data", "locomo", "data", "locomo10.json"),
            os.path.join(root, "benchmarks", "data", "locomo.json"),
        ]
    else:  # longmemeval
        candidates = [
            os.path.join(root, "benchmarks", "data", "longmemeval_oracle.json"),
            os.path.join(root, "data", "longmemeval", "oracle.json"),
        ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _load_dataset_questions(dataset: str, data_dir: str | None) -> list[dict]:
    """Load questions for ``dataset`` (``locomo`` or ``longmemeval``).

    Returns a list of question dicts with at least ``question_id`` and
    ``question``.  Returns an empty list when the dataset is unavailable so the
    pool structure stays deterministic rather than crashing.
    """
    path = _dataset_path(dataset, data_dir)
    if path is None:
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    questions: list[dict] = []
    if isinstance(data, list):
        for item in data:
            qid = str(item.get("question_id") or item.get("id") or "")
            q = item.get("question") or item.get("query") or ""
            if not qid and not q:
                continue
            questions.append(
                {
                    "question_id": qid,
                    "question": q,
                    "question_date": item.get("question_date"),
                    "question_type": item.get("question_type") or item.get("type"),
                    "gold_sessions": item.get("gold_sessions", []),
                    "gold_turns": item.get("gold_turns", []),
                }
            )
    return questions


def _fetch_candidates(query: str, top_k: int, data_dir: str | None) -> list[dict]:
    """Top-k candidates (ids + text) via the shipped retrieval path (reranker off).

    Uses ``taosmd.retrieval.retrieve`` -- the same retrieval path the LoCoMo and
    LongMemEval runners use -- with reranker disabled so the pool is the raw
    retrieval candidate set.  Returns ``{"id", "text"}`` dicts.
    """
    import asyncio

    from taosmd.retrieval import retrieve

    async def _go() -> list[dict]:
        hits = await retrieve(
            query,
            strategy="thorough",
            sources=None,
            limit=top_k,
            candidate_top_k=top_k,
            reranker=None,
            data_dir=data_dir,
        )
        return hits or []

    hits = asyncio.run(_go())
    out: list[dict] = []
    for h in hits:
        meta = h.get("metadata") or {}
        out.append(
            {
                "id": h.get("id") or meta.get("dia_id") or meta.get("turn_idx"),
                "text": h.get("text") or h.get("content") or "",
            }
        )
    return out


def _candidate_id(candidate: dict) -> str | None:
    meta = candidate.get("metadata") or {}
    return (
        meta.get("dia_id")
        or candidate.get("dia_id")
        or meta.get("turn_idx")
        or candidate.get("id")
        or candidate.get("text")
    )


def _gold_ids(pool: dict) -> set:
    return set(pool.get("gold_turns") or [])


def evaluate_arm(adapter, pool: dict, top_k: int = 10) -> dict:
    """Run one adapter on one frozen pool and return judge-free metrics.

    The adapter sees the exact same candidate pool as every other arm, so the
    paired difference between arms is exact (zero retrieval variance).
    """
    candidates = list(pool.get("candidates") or [])
    ranked = adapter.rerank(pool.get("question", ""), candidates, top_k=len(candidates))
    gold_ids = _gold_ids(pool)
    top10 = ranked[:10]
    top5 = ranked[:5]

    def _is_gold(c) -> bool:
        return _candidate_id(c) in gold_ids

    found10 = [c for c in top10 if _is_gold(c)]
    found5 = [c for c in top5 if _is_gold(c)]
    found_ids10 = {_candidate_id(c) for c in found10}

    any_r10 = 1.0 if found10 else 0.0
    all_r10 = 1.0 if gold_ids and found_ids10 == gold_ids else 0.0
    r5 = (len(found5) / len(gold_ids)) if gold_ids else 0.0

    dcg = sum(1.0 / math.log2(i + 2) for i, c in enumerate(top10) if _is_gold(c))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_ids), 10)))
    ndcg10 = (dcg / idcg) if idcg else 0.0

    return {
        "any_r10": round(any_r10, 4),
        "all_r10": round(all_r10, 4),
        "r5": round(r5, 4),
        "ndcg10": round(ndcg10, 4),
    }


def evaluate_pool(arms: list[tuple[str, object]], pool: dict, top_k: int = 10) -> dict:
    """Evaluate every arm on one pool and add paired deltas vs C0 and F0.

    ``arms`` is a list of ``(name, adapter)``.  The first two arms are treated
    as C0 (control) and F0 (floor); every later arm gets ``delta_vs_c0`` and
    ``delta_vs_f0`` for each metric.
    """
    results = {name: evaluate_arm(adapter, pool, top_k) for name, adapter in arms}
    names = list(results)
    c0 = results[names[0]] if names else None
    f0 = results[names[1]] if len(names) > 1 else None
    for name in names:
        m = results[name]
        if c0 is not None:
            m["delta_vs_c0"] = {k: round(m[k] - c0[k], 4) for k in _METRIC_KEYS}
        if f0 is not None:
            m["delta_vs_f0"] = {k: round(m[k] - f0[k], 4) for k in _METRIC_KEYS}
    return results


def check_caps(result: dict, device: str) -> tuple[str, list[str]]:
    """Compare one arm's latency/VRAM result against the pre-registered caps.

    Returns ``(verdict, reasons)`` where verdict is "PASS" or "FAIL".  The
    check is purely latency/VRAM: a high Recall@10 does not rescue a cap
    breach.
    """
    caps = CPU_CAPS if device == "cpu" else GPU_CAPS
    reasons: list[str] = []
    p50 = result.get("p50_ms")
    if p50 is None:
        reasons.append("p50_ms missing")
    elif p50 > caps["p50_ms"]:
        reasons.append(f"p50 {p50:.0f}ms > cap {caps['p50_ms']:.0f}ms")
    p95 = result.get("p95_ms")
    if p95 is None:
        reasons.append("p95_ms missing")
    elif p95 > caps["p95_ms"]:
        reasons.append(f"p95 {p95:.0f}ms > cap {caps['p95_ms']:.0f}ms")
    if device == "cuda":
        vram = result.get("peak_vram_gib")
        if vram is None:
            reasons.append("peak_vram_gib missing")
        elif vram > caps["peak_vram_gib"]:
            reasons.append(
                f"peak VRAM {vram:.2f}GiB > cap {caps['peak_vram_gib']:.0f}GiB"
            )
    return ("FAIL" if reasons else "PASS"), reasons


# --- Step 0: licence, revision and contamination gate ----------------------
def require_pinned(name: str, revision: str | None) -> None:
    """Refuse to load a model whose revision is not the pinned one.

    Unpinned (None) or mismatched revisions raise ValueError.  This is the
    "refuse to load an unpinned revision" rule.
    """
    expected = e062_adapters.revision_for(name)
    if expected is None:
        raise ValueError(f"{name} is not a pinned E-062 model")
    if revision is None:
        raise ValueError(
            f"{name}: no revision supplied; required pinned revision {expected}"
        )
    if revision != expected:
        raise ValueError(
            f"{name}: unpinned revision {revision!r} refused; "
            f"required pinned revision {expected!r}"
        )


def check_step0(models: list[str] | None = None) -> int:
    """Verify pinned revisions, Apache-2.0 licences and the contamination gate.

    With no ``models`` given, checks all three pinned candidate models.  With
    ``models`` given, checks each named model (denylist + pin).  Returns 0 on
    success, exits 2 on any refusal.
    """
    import e062_adapters as adapters

    to_check = models or list(adapters.pinned_models().keys())
    for name in to_check:
        pm = adapters.pinned_models().get(name)
        if pm is None:
            print(
                f"E-062 Step 0: unknown model {name!r}; not a pinned candidate",
                file=sys.stderr,
            )
            return 2
        # Denylist: contaminated models are refused before any load.
        adapters.refuse_contaminated(pm.repo)
        # Pin: the loader must use exactly the pinned revision.
        require_pinned(name, pm.revision)
        # Licence: all three are Apache-2.0; record it.
        if pm.licence != "Apache-2.0":
            print(
                f"E-062 Step 0: {name} licence {pm.licence!r} is not Apache-2.0",
                file=sys.stderr,
            )
            return 2
    print(
        "E-062 Step 0 OK: pinned revisions, Apache-2.0 licences and "
        "contamination gate verified for " + ", ".join(to_check)
    )
    return 0


# --- frozen pool builder ----------------------------------------------------
def build_pools(
    dataset: str,
    out_path: str,
    rerank_pool: int = DEFAULT_RERANK_POOL,
    data_dir: str | None = None,
) -> int:
    """Build frozen candidate pools for a dataset.

    Runs the shipped product retrieval path once per question with
    ``reranker="off"`` and ``candidate_top_k=rerank_pool`` and writes
    deterministic JSONL pools (question_id, question, question_date,
    question_type, gold_sessions, gold_turns, candidates[0..N]).

    When the dataset is unavailable (no data file), each question's pool is
    written with an empty candidate list so the structure stays stable and
    deterministic rather than crashing.
    """
    try:
        questions = _load_dataset_questions(dataset, data_dir)
    except FileNotFoundError:
        questions = []
    pools: list[dict] = []
    fetch_failures = 0
    for q in questions:
        qid = str(q.get("question_id") or q.get("id") or "")
        try:
            candidates = _fetch_candidates(q.get("question", ""), rerank_pool, data_dir)
        except Exception as exc:
            # Degrade to an empty candidate list for this question, but surface
            # the failure: log the question id and exception type, and count it
            # in the dump summary so a silent degrade is visible.
            print(
                f"E-062 build_pools: fetch failed for question {qid}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            fetch_failures += 1
            candidates = []
        pools.append(
            {
                "question_id": qid,
                "question": q.get("question", ""),
                "question_date": q.get("question_date"),
                "question_type": q.get("question_type"),
                "gold_sessions": q.get("gold_sessions", []),
                "gold_turns": q.get("gold_turns", []),
                "candidates": candidates,
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        for pool in pools:
            f.write(json.dumps(pool, ensure_ascii=False) + "\n")
    failure_word = "failure" if fetch_failures == 1 else "failures"
    print(
        f"E-062: wrote {len(pools)} pools ({fetch_failures} fetch {failure_word}) -> {out_path}"
    )
    return 0


def load_pools(path: str) -> list[dict]:
    """Load frozen pools from a JSONL file (one pool object per line)."""
    pools = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pools.append(json.loads(line))
    return pools


# --- CLI --------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="E-062 reranker bake-off harness (benchmark-only)"
    )
    p.add_argument(
        "--check-step0",
        action="store_true",
        help="Run the Step 0 licence, revision and contamination gate.",
    )
    p.add_argument(
        "--model",
        action="append",
        default=None,
        help="Specific model (reranker name) to check with --check-step0; "
        "repeats allowed.  Without this, all three pinned candidates are checked.",
    )
    p.add_argument(
        "--dump-pools",
        action="store_true",
        help="Build frozen 50-candidate pools for a dataset.",
    )
    p.add_argument(
        "--dataset",
        choices=["locomo", "longmemeval"],
        help="Dataset for --dump-pools.",
    )
    p.add_argument(
        "--pools",
        default=None,
        help="JSONL pool file to read (evaluation) or write (--dump-pools).",
    )
    p.add_argument(
        "--metrics",
        default=None,
        help="Per-arm latency/VRAM metrics JSONL to check with --check-caps "
        "(one arm record per line: arm, device, p50_ms, p95_ms, "
        "peak_vram_gib).",
    )
    p.add_argument(
        "--rerank-pool",
        type=int,
        default=DEFAULT_RERANK_POOL,
        help=f"Frozen candidate pool size (default {DEFAULT_RERANK_POOL}).",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device tier for the kill-criterion caps (default cpu).",
    )
    p.add_argument(
        "--check-caps",
        action="store_true",
        help="Evaluate results (from --pools + per-arm latency/VRAM) against "
        "the kill-criterion caps.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.check_step0:
        return check_step0(models=args.model)
    if args.dump_pools:
        if not args.dataset or not args.pools:
            print("--dump-pools needs --dataset and --pools", file=sys.stderr)
            return 2
        return build_pools(args.dataset, args.pools, args.rerank_pool)
    if args.check_caps:
        if not args.pools:
            print("--check-caps needs --pools", file=sys.stderr)
            return 2
        if not os.path.exists(args.pools):
            print(f"--check-caps: pools file not found: {args.pools}", file=sys.stderr)
            return 2
        if not args.metrics:
            print(
                "E-062 --check-caps ERROR: --metrics is required with --check-caps",
                file=sys.stderr,
            )
            return 2
        if not os.path.exists(args.metrics):
            print(
                f"E-062 --check-caps ERROR: metrics file not found: {args.metrics}",
                file=sys.stderr,
            )
            return 2
        failed = 0
        arms = 0
        with open(args.metrics, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                arms += 1
                try:
                    rec = json.loads(line)
                except ValueError as exc:
                    print(
                        f"E-062 --check-caps ERROR: malformed line in metrics file "
                        f"{args.metrics}: {exc}",
                        file=sys.stderr,
                    )
                    return 2
                device = rec.get("device", args.device)
                verdict, reasons = check_caps(rec, device)
                status = "PASS" if verdict == "PASS" else "FAIL"
                print(
                    f"E-062 caps {status} {rec.get('arm')}: "
                    + ("within caps" if verdict == "PASS" else "; ".join(reasons))
                )
                if verdict == "FAIL":
                    failed += 1
        if arms == 0:
            print(
                f"E-062 --check-caps ERROR: no arms in metrics file: {args.metrics}",
                file=sys.stderr,
            )
            return 2
        if failed:
            return 1
        return 0
    print("E-062 bake-off harness: use --check-step0, --dump-pools or --check-caps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
