### Fixed

- E-062 reranker bake-off: `benchmarks/e062_rerank_bakeoff.py --check-caps` now fails when it has nothing to check.

  WHY: the caps check is a kill-criterion gate, but leaving out `--metrics`, or pointing it at a missing file, checked no arms and exited 0, which read as a pass.

  WHAT changed: `--check-caps` exits 2 with an `ERROR:` line on stderr when `--metrics` is missing, when the metrics file does not exist, when it holds no arms, or when a line is not valid JSON. Exit 1 still means an arm is over its caps and exit 0 that every arm is within them.

  `--pools` is still required with `--check-caps`, but the file is no longer read: nothing in the check used its contents.

- E-062 pool dump: `--dump-pools` no longer hides retrieval failures. A question whose candidates could not be fetched still gets an empty candidate list, but its id and the error are printed to stderr and the closing summary counts the failures. Check that count is 0 before using the pools.

### How to use

    python3 benchmarks/e062_rerank_bakeoff.py --check-caps --pools pools.jsonl --metrics metrics.jsonl --device cpu

### Upgrade notes

A script that ran `--check-caps` without `--metrics` and relied on exit 0 will now stop with exit 2; pass the metrics file. Benchmark tooling only: the library and its defaults are unchanged.
