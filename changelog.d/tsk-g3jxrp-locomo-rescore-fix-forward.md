# Fix-forward: locomo_rescore validates input on every path (PR #932 / #939)

## WHAT
- `benchmarks/locomo_rescore.py`: added one loader (`_load_results_doc`) used by both the default offline path and the `--rejudge-model` path. It catches read/parse failures (`OSError`, `ValueError`) and rejects a non-dict root or a non-list `results` with `ERROR:` on stderr and exit 2 (no traceback).
- `tests/test_locomo_rescore_input_validation.py`: covers invalid JSON (`nope`), top-level list (`[1,2]`), non-list `results` (`{"results": {}}`), and a missing file on BOTH paths, asserting exit code 2 and `ERROR:` on stderr.

## WHY
PR #939 guarded only the `--rejudge-model` path. The default offline path still crashed with a traceback (JSONDecodeError / AttributeError) on the same bad inputs, and a missing file was not covered.

## HOW TO USE
```bash
python3 benchmarks/locomo_rescore.py run.json
python3 benchmarks/locomo_rescore.py run.json --rejudge-model judge-a:latest
```
Bad input now exits 2 with a clear `ERROR:` line instead of a traceback.

## BREAKING CHANGES
- Bad input now exits 2 (not 1 / uncaught exception) with an `ERROR:` prefix on both paths.

## LIMITATIONS
- Resume and provenance behavior for valid inputs is unchanged.

Migration: reversible
