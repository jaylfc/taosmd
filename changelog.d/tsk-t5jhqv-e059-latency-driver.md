### Added

- `benchmarks/e059_latency.py`: runs and summarises the E-059 latency tie-break between the six tied Qwen4 settings.

  WHY: the registered tie-break is the lowest median time of the single reader call over the same 60 questions. The runners already saved that time and the token counts for every question, but nothing ran the settings one at a time in a fair order or compared the results.

  WHAT it does: `run` takes the first 30 ids of each E-059 screen file and runs all six settings on each question, one request at a time, after one untimed warm-up per setting. The order changes per question so each setting goes first equally often. Settings with the same reasoning effort share the start of their prompt, so each of a pair also comes before the other equally often; otherwise one would keep the benefit of a warm prefix cache. `summary` prints p50, p95, mean tokens and the longest gateway queue wait per setting, fastest first.

### How to use

    python3 benchmarks/e059_latency.py run --ids IDS_DIR --out OUT_DIR --taostask-ref LEASE --dry-run
    python3 benchmarks/e059_latency.py run --ids IDS_DIR --out OUT_DIR --taostask-ref LEASE
    python3 benchmarks/e059_latency.py summary --out OUT_DIR

`--dry-run` lists the 360 planned runs. `--limit 2` is a quick pipeline check with one question from each dataset; give it its own `--out`. Running the same command again continues where it stopped and retries failures. `summary` exits 2 if any of the 360 timings is missing, so a partial run cannot pick a winner.

### Known limitations

The `off` and `xhigh` settings share no prompt prefix with another setting, so turn the engine's prefix cache off during the run for a fully even comparison. Benchmark tooling only: the library, the runners and the results format are unchanged.
