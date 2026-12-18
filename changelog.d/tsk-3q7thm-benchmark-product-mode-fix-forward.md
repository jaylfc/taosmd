# Benchmark product-mode prompt overflow: fix-forward of PR #917

## Fixed

- The OpenAI-compatible reader path in both benchmark runners no longer issues Ollama tokenize or generate requests to the reader endpoint. Previously every product-mode question sent an extra `POST /api/tokenize` (and often a `POST /api/generate` fallback) to the same URL as the reader, so the request landed on the OpenAI gateway instead of a local Ollama service. That polluted the request trace, wasted a call per question, and could make a runner skip the real reader answer. The reader now sends exactly one `POST {base}/v1/chat/completions` per question, and the runner reports `prompt_tokens` from the response metadata. On this path no local `num_ctx` cap is applied; a single note is printed at startup explaining that the reader manages its own context window.
- A reader response without a `usage` block yields `prompt_tokens = None`. The run summary compared that against an integer (`None > max_prompt_tokens`) and crashed the whole run. The value is now normalised to 0, so runs with no usage metadata finish normally and report `max_prompt_tokens = 0`.
- Removed the committed result file `benchmarks/results/locomo_20261216_172637.json`. It leaked a per-run `/tmp` pytest path and contained a nonsensical `reader_overhead_tokens` of `-50000`. The test that produced it now passes an explicit `--out` under `tmp_path`, so test runs never write into `benchmarks/results/`.
- Updated the pinned reader-payload regression tests for LoCoMo and LongMemEval to the product-mode payload the runners now actually send (dynamic `num_ctx` margin, `num_predict=100`). The call selection now targets the reader request rather than the token-counting request, so the assertions still check the exact bytes on the wire.

## What changed, and where

- `benchmarks/locomo_runner.py` and `benchmarks/longmemeval_runner.py`: token counting and overflow detection run only on the Ollama and llama-server paths (`reader is None`). The OpenAI reader path calls the reader directly.
- `benchmarks/locomo_runner.py` and `benchmarks/longmemeval_runner.py`: a one-time startup note on the OpenAI path states that no local `num_ctx` cap is applied.
- `tests/test_locomo_openai_overflow_fix.py`: new tests that a product-mode OpenAI run makes exactly one reader POST with no tokenize calls, and that a response without usage does not crash the summary.

## Why

PR #917 (branch `exec/tsk-chhun5`, head `842ba2324`) was blocked and stale: a committed bogus result artifact, a `None > int` crash when the reader returned no usage, and 19 failing tests on the OpenAI reader path. This fragment carries that fix forward on the current base.

## How to use it

No flag or configuration change is required. Both runners keep the CLI surface introduced by PR #917:

- `python benchmarks/locomo_runner.py --dataset DS.json --context product --reader-ctx-tokens 100000 --out OUT.json` uses the local Ollama reader, counts prompt tokens, and skips a reader call when the prompt exceeds the effective `num_ctx` (explicit `--reader-num-ctx N` or `--reader-ctx-tokens + --reader-overhead-tokens`).
- `python benchmarks/longmemeval_runner.py --llm --context product --reader-ctx-tokens 100000 --out OUT.json` behaves the same way.
- Adding `--llm-backend openai --llm-server-url URL --model NAME` switches either runner to the OpenAI reader. The reader sends one chat-completions request per question and no Ollama tokenize request.

The API path for agents is unchanged: `benchmarks/openai_reader.py:ReaderConfig.answer(client, user, system=...)` returns `(answer, meta)` and is the single entry point for the OpenAI reader in both runners.

## Upgrade notes

No migration, restart, or config change. Re-run any product-mode command that previously used `--llm-backend openai`; results now carry `prompt_tokens` from the gateway response and no longer crash when that field is absent. Roll back by reverting this commit; no stored data is changed.

## Breaking changes

None. The Ollama and llama-server reader payloads and the overflow behaviour are unchanged.

## Limitations

- Overflow detection and `--reader-num-ctx` apply only to the Ollama and llama-server paths. The OpenAI gateway's context window is not known to the runner, so no local cap or overflow skip is applied there and `max_prompt_tokens` stays 0 unless the gateway reports usage.
- The tokenize fallback still needs an Ollama service that exposes `/api/tokenize` or `/api/generate`; if neither answers, the counted value is 0 and no overflow is flagged.
- Benchmark-only change. No taosmd core setting, model, or recipe is affected.
