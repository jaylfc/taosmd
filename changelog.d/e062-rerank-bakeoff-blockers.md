### Fixed

- E-062 reranker bake-off (`benchmarks/e062_rerank_bakeoff.py`): `check_caps` no longer treats missing latency/VRAM metrics as a pass. A missing `p50_ms` or `p95_ms` (any device) or `peak_vram_gib` (cuda) now fails with a reason naming the metric, so `check_caps({}, 'cuda')` is `FAIL` instead of `PASS`. The kill-criterion gate can no longer silently approve an arm that never reported metrics.

- E-062 reranker bake-off: `build_pools` no longer raises `NotImplementedError`, so `--dump-pools` no longer crashes. It dumps frozen top-k candidate pools (candidate ids and text) as JSONL for `--dataset locomo` and `--dataset longmemeval`, running the shipped product retrieval path (`taosmd.retrieval.retrieve`, `reranker` off, `candidate_top_k` set to the pool size) once per question. When no dataset file is present it writes each question's pool with an empty candidate list instead of crashing, keeping the pool structure stable and deterministic.

- E-062 reranker bake-off: `--check-caps` is wired up instead of being a no-op that exits 0. It now requires `--pools` (a missing pools file is an error, exit 2), reads the per-arm `--metrics` JSONL, runs `check_caps` against the pre-registered CPU/CUDA caps for every arm, and exits non-zero when any arm fails. CLI path: `benchmarks/e062_rerank_bakeoff.py --check-caps --pools pools.jsonl --metrics metrics.jsonl --device cpu|cuda`.

PR #901 fix-forward (carried from exec/tsk-4hqa7r, b218dc516). Benchmark-only: no shipped taosmd default, model, or recipe is changed.
