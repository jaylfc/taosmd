# Fix-forward PR #932: locomo_rescore --out, provenance, resume parity, input validation

## WHAT
Fixed three input validation blockers in `benchmarks/locomo_rescore.py` and shipped the user-visible changes from the original PR #932:
- `--out` flag to choose the output path (default: `<input>.rejudge.<model>.json`)
- Judge provenance recorded in output (model, digest, prompt SHA256, source file SHA256, judge URL)
- Per-row resume: interrupted rejudge runs resume judging only remaining rows on rerun
- Input validation: invalid JSON, top-level list, non-dict root, non-list `results` all exit 2 with clear ERROR message

## WHERE
- `benchmarks/locomo_rescore.py`: input validation fixes, provenance, resume, --out flag
- `tests/test_locomo_rescore_parity.py`: existing tests for provenance, resume, --out
- `changelog.d/tsk-g3jxrp-locomo-rescore-fix-forward.md`: this entry

## WHY
PR #932 (branch exec/tsk-dyvxnf, head 5eaff8baf) was blocked on three input validation issues:
1. `json.loads(raw)` unguarded — invalid JSON caused traceback with exit 1
2. Top-level JSON list or non-dict root caused `AttributeError` with exit 1
3. `results` field as non-list (string or dict) caused `ValueError` with exit 1
All three now exit 2 via the script's `ERROR:` path with a clear message.

## HOW TO USE
```bash
# Basic rejudge with explicit output
python3 benchmarks/locomo_rescore.py run.json --rejudge-model judge-a:latest --out my_output.json

# Resume after interruption — same command, only remaining rows are judged
python3 benchmarks/locomo_rescore.py run.json --rejudge-model judge-a:latest --out my_output.json

# Offline date-tolerant mode (no --rejudge-model) writes .rescored.json sidecar
python3 benchmarks/locomo_rescore.py run.json
```

The output JSON now contains a `rejudge` object keyed by model with `provenance`:
```json
{
  "rejudge": {
    "judge-a:latest": {
      "provenance": {
        "model": "judge-a:latest",
        "digest": "sha256:abc123...",
        "digest_current": "sha256:abc123...",
        "judge_url": "http://localhost:11434",
        "prompt_sha256": "...",
        "rescore_source": {"file": "run.json", "sha256": "..."}
      }
    }
  }
}
```

## UPGRADE NOTES
- Output file naming changed from `.rescored.json` to `.rejudge.<model>.json` when using `--rejudge-model`. Scripts that glob for `.rescored.json` must be updated.
- Resume is automatic: rerun the same command with the same `--out` to continue.
- Changing the input file, judge model, or judge prompt requires a new `--out` path (script enforces this).
- Input validation is stricter: only JSON objects with a `results` list are accepted.

## BREAKING CHANGES
- Output file name pattern changed (`.rescored.json` → `.rejudge.<model>.json` for rejudge runs).
- The script now exits 2 (not 1) on bad input with `ERROR:` prefix.

## LIMITATIONS
- Resume only works within the same `--out` file; changing `--out` starts fresh.
- Provenance digest comparison requires Ollama `/api/tags` to report model digests.

Migration: reversible
