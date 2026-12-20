### Changed

- Benchmark runners, `--context product` on Ollama: a prompt that does not fit the model's window is now refused and recorded instead of being silently shortened.

  WHY: the evidence budget is counted with an estimate. When the estimate was low, the prompt could be longer than the window, Ollama cut part of it, and the question was still scored as if the model had read everything.

  WHAT changed: both runners send `truncate: false`, so Ollama returns an error for a prompt that is too long. LoCoMo writes the row with `overflow: true` and an empty answer, counts it as wrong and prints a warning with the number of such questions. LongMemEval counts it as a failed reader call, so the run ends with an error as it does for a timeout. LoCoMo does the same for a llama-server reader that reports the prompt as too long.

- The room kept free for the guidance, question and answer is now the larger of 1536 tokens and 15 percent of `--reader-ctx-tokens` (it was always 1536). A budget of 100000 now asks for a 115000 token window instead of 101536.

- LoCoMo product mode limits answers to 100 tokens, as LongMemEval product mode already did. `--num-predict` overrides it, and `--thinking-mode` runs have no limit unless you set one.

### Added

- `--reader-num-ctx` in `benchmarks/locomo_runner.py` and `benchmarks/longmemeval_runner.py` sets the exact Ollama window. The run stops before it starts if the budget plus the overhead does not fit.
- Result files: LoCoMo rows carry `prompt_tokens` (the server's own count) and `overflow`, and its `meta` carries `reader_num_ctx`, `overflow_count` and `max_prompt_tokens`. LongMemEval product-mode files carry `overflow_count`, and `product.overflow` on a failed question. The `openai` backend is not checked for this: the LoCoMo fields are null and the LongMemEval ones are left out.

### How to use

    python benchmarks/locomo_runner.py --context product --reader-ctx-tokens 24000 --reader-num-ctx 32768

### Upgrade notes

Default product-mode runs on Ollama use a larger window and, for LoCoMo, a 100 token answer limit, so they are not directly comparable with earlier ones and need more memory. To repeat the old window pass `--reader-overhead-tokens 1536`. A LoCoMo run started before this change cannot be continued with `--resume`. Runs on the `openai` backend (E-059) send the same requests as before; LongMemEval result files from that backend now store `reader_num_ctx` as null, because the gateway sets its own window.

### Known limitations

Needs an Ollama version that knows `truncate` (checked in the 0.33.3 source, not yet against a live server). An older one ignores it; LongMemEval then still flags a full window as `prompt_truncated`. The refusal is recognised by the wording of the server's error, so a server with different wording shows up as an ordinary failed call.
