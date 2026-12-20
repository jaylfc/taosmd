### Added

- `benchmarks/e059_latency.py`: runs and summarises the E-059 latency tie-break between the six tied Qwen4 settings.

  WHY: the registered tie-break is the lowest median time of the single reader call over the same 60 questions. The runners already saved that time and the token counts for every question, but nothing ran the settings one at a time in a fair order or compared the results.

  WHAT it does: `run` takes the first 30 ids of each E-059 screen file and runs all six settings on each question, one request at a time, after one untimed warm-up per setting. The order changes per question so each setting goes first equally often. Settings with the same reasoning effort share the start of their prompt, so each of a pair also comes before the other equally often; otherwise one would keep the benefit of a warm prefix cache.

  An unrelated, untimed request goes out before every run so the engine no longer holds the previous prompt. A run is rejected, and redone next time, when its reply says that more than 32 prompt tokens came from the cache or does not say at all. `summary` prints p50, p95, the largest cached token count, mean tokens and the longest gateway queue wait per setting, fastest first.

- Benchmark results from the OpenAI-compatible reader record `cached_tokens` for each question: how much of the prompt the server took from its cache, or `null` when it does not report it.

### How to use

    python3 benchmarks/e059_latency.py run --ids IDS_DIR --out OUT_DIR --taostask-ref LEASE --dry-run
    python3 benchmarks/e059_latency.py run --ids IDS_DIR --out OUT_DIR --taostask-ref LEASE
    python3 benchmarks/e059_latency.py summary --out OUT_DIR

`--dry-run` lists the 360 planned runs. `--limit 2` is a quick pipeline check with one question from each dataset; give it its own `--out`. Running the same command again continues where it stopped and retries failures. `summary` exits 2 if any of the 360 timings is missing, so a partial run cannot pick a winner.

### Known limitations

The server must report `usage.prompt_tokens_details.cached_tokens`; without it every run is rejected. Nothing else may use the engine during the run. Benchmark tooling only: the library is unchanged, and older results files stay readable.
