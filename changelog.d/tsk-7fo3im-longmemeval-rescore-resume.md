### Fixed

- `benchmarks/longmemeval_rescore.py` resumes against the right judge when two judge names look alike.

  WHY: the default output name replaces characters such as `:` with `_`, so `a:b` and `a_b` share one output file. On resume the first entry whose cleaned-up name matched was used, even when an entry for the exact model was also there, so the protocol and prompt checks could be made against another judge's record.

  WHAT changed: an entry whose name equals the requested `--rejudge-model` is used first; the cleaned-up match is only a fallback.

- A results file that is not valid JSON, or that has no `results` list, now stops with an `ERROR:` line and exit 2 instead of a Python traceback, the same as a missing file.

### How to use

    python3 benchmarks/longmemeval_rescore.py results.json --rejudge-model qwen3:4b-instruct-2507

Run the same command again to resume. Use `--out` to give look-alike judge names separate files.

### Upgrade notes

Existing output files resume as before. Benchmark tooling only: the library is unchanged.

### Known limitations

A hand-edited output file whose `rejudge` entries are not objects still fails with a traceback.
