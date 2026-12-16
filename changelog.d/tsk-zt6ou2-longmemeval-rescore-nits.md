Fixes from LongMemEval rescore re-review (tsk-zt6ou2):

- `_write_atomic` now uses a unique temp file in the output directory, so an
  input named `run.json.tmp` with `--out run.json` can never be aliased and
  overwritten. The output keeps the usual umask mode, and a failed write
  leaves no temp file behind.
- When the input file is itself a rescore output, every `rejudge` record for
  the selected model (per row and top level) is dropped before scoring into a
  fresh output, so verdicts are never carried over unchecked.
- Removed dead loop in `longmemeval_runner.py` that set
  `data["correct"] = None` on summary counters after a `--no-inline-judge` run.
- Removed redundant final `_write_atomic` call in `rescore()` (the loop
  already writes after each row; the final write was a no-op duplicate).
- The strict judge closure does not pass `question_type`, now documented: it
  picks the abstention prompt from the `question_id` `_abs` suffix and the
  rest of its prompt does not depend on the question type.
- Aligned docstring for `REQUIRED_ROW_KEYS` with the actual required keys
  (`answer`, `question_id`, `gold_answer`, `question`, `question_type`).
- On resume, refuse when the saved provenance model (original name) differs
  from the requested `--rejudge-model`. Sanitized names like `a:b` and `a_b`
  collide on the default output path; comparing originals prevents silent
  cross-contamination.
- Missing or unreadable input now exits 2 with an `ERROR:` line, and the
  official-judge module is validated before attempting to read the input.
- Restored note in `REPRODUCE-longmemeval.md` that the judge model comes
  from `--rejudge-model`.
- Added test pinning that `--judge-url` defaults to `REMOTE_LLM_URL`.
