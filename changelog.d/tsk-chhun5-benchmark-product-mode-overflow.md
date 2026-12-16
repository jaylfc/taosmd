# Benchmark runners product mode: token counting and overflow handling

## Summary

The LongMemEval and LoCoMo benchmark runners' `--context product` mode now properly handles Ollama context window sizing and prompt overflow detection.

## Changes

### New flag: `--reader-num-ctx`
Both runners accept a new optional `--reader-num-ctx N` flag that sets the exact Ollama `num_ctx` window for the reader. When provided:
- The runner validates that `--reader-ctx-tokens + --reader-overhead-tokens <= N` and refuses to start if exceeded
- The runner also refuses to start if `--reader-num-ctx < --reader-ctx-tokens`

### Dynamic overhead margin
When `--reader-num-ctx` is not provided, the overhead margin now scales with the evidence budget:
- `max(1536, ceil(0.15 * reader_ctx_tokens))` instead of a fixed 1536 tokens
- This prevents silent truncation when using larger evidence budgets

### Prompt token counting before reader calls
Before each reader call, the full prompt is tokenized using the reader's own tokenizer:
- Tries `POST /api/tokenize` first (Ollama 0.1.34+)
- Falls back to `POST /api/generate` with `num_predict=0` and `cache_prompt=false` to get `prompt_eval_count` without caching the prompt prefix
- The fallback no longer uses `keep_alive: 0` which would unload the model

### Overflow detection and recording
If the prompt token count exceeds `num_ctx`:
- The question is recorded as `overflow` with both the prompt token count and `num_ctx`
- The reader is not called (no wasted API call)
- Overflow count and max prompt tokens are reported in the run summary
- Overflow questions do not count as reader failures

### LoCoMo product mode fixes
- Each row now carries `prompt_tokens` (previously missing)
- The reader request now uses `num_predict=100` (matching LongMemEval product mode)

### Run summary
Both runners now print a product-mode run summary at the end:
```
PRODUCT MODE RUN SUMMARY
  reader_num_ctx:         32768
  overflow questions:     2
  max prompt tokens:      35000
```

## Testing
Added tests covering:
- Prompt overflow detection and reader skip
- `--reader-num-ctx` budget validation (too small, too large)
- Dynamic overhead margin scaling
- LoCoMo rows include `prompt_tokens` and `num_predict`
