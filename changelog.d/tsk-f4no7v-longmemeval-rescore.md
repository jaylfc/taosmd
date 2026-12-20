### Added

- LongMemEval benchmark: generate now, judge later. `benchmarks/longmemeval_runner.py --no-inline-judge` saves every answer without calling a judge (each row carries `question_id` and `gold_answer`, `correctness` is `null`, judging pending), and the new `benchmarks/longmemeval_rescore.py` scores a saved results file afterwards.

  With an inline judge the reader and the judge share one GPU, which slows generation and, on a single card, can starve one of them into timeouts. Splitting the two lets the reader keep the GPU to itself and lets the same saved answers be scored by several judges without generating them again.

  Two-step use, as in the E-059 section of `benchmarks/REPRODUCE-longmemeval.md`:

  ```
  python benchmarks/longmemeval_runner.py --limit 500 --llm --no-inline-judge ...
  python benchmarks/longmemeval_rescore.py results.json --rejudge-model qwen3:4b-instruct-2507
  python benchmarks/longmemeval_rescore.py results.json --rejudge-model llama3.1:8b
  ```

  The rescore tool uses the runner's own judge prompts and gate (`--judge-protocol strict` by default; `official` needs `benchmarks/longmemeval_official_judge.py`), reaches Ollama at `--judge-url` (default `TAOSMD_OLLAMA_URL`), and never overwrites its input: it writes `<input>.rejudge.<model>.<protocol>.json` unless `--out` is given. The output records the judge model, the Ollama digest when one is reported, the protocol and the sha256 of each judge prompt, with overall and per-type accuracy, abstention accuracy and the false-abstention rate on answerable questions. If a judge call fails it exits 1, and running the same command again resumes from the first unjudged row. Only schema-2 rows with a saved `question_id` and `gold_answer` can be rescored; older results files must be regenerated. Benchmark tooling only: the library is unchanged.
