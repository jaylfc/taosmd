# Reproducing the LongMemEval-S 97.0% Recall@5 headline

This is the pinned recipe for the headline number taOSmd publishes on
LongMemEval-S. Anyone with the repo, the dataset, and the ONNX model can
re-run it and get the same result. It exists because the repo previously could
not reproduce its own headline: the dataset lived as an untracked file and the
exact recipe was never written down, which is how the number came to be
mislabelled for a while (see "What this number is" below).

## What this number is (and is not)

The headline is **97.0% Recall@5**, a *retrieval* metric: for each question,
does at least one gold answer session appear in the top 5 retrieved sessions.
It is the `query_expand` configuration of `longmemeval_enhanced.py`, scoring
485 of 500 questions.

It is **not** end-to-end QA accuracy and **not** an LLM-as-judge score. A
separate harness measures the genuine end-to-end Judge number (retrieve, then
generate an answer, then grade it); that is tracked as E-012 and is a much
lower number, because retrieval being solved does not mean the small local
generator answers correctly. Post-N-017 (PR #176 fixed a judge verdict-parser
bug that counted INCORRECT as a pass), the corrected full-500 Judge baseline
is 42.8% (qwen3.5:9b) / 51.2% (llama3.1:8b). Do not describe this Recall@5
figure as Judge accuracy.

The comparison point is MemPalace, which reports 96.6% Recall@5 (raw semantic
search) on the same set with the same metric, so the head-to-head is like for
like. Source: [MemPalace BENCHMARKS.md](https://github.com/MemPalace/mempalace/blob/develop/benchmarks/BENCHMARKS.md)
(verified March 2026; re-checked 2026-12-21).

## Prerequisites

- Dataset: `benchmarks/data/longmemeval_s_full.json` (500 questions). It is
  gitignored for size; see `benchmarks/data/README.md` for the identity, the
  sha256 pin, and how to obtain it.
- Embedding model: `models/minilm-onnx/` (all-MiniLM-L6-v2 exported to ONNX,
  384 dim). This is the same model family MemPalace uses, chosen so the
  comparison is fair.
- A Python env with the repo installed (`pip install -e .`) plus
  `onnxruntime`, `httpx`, `bm25s`, and `spacy`. No GPU and no Ollama are
  needed: this is pure CPU ONNX retrieval.

## The command

```bash
python benchmarks/longmemeval_enhanced.py --limit 500 --top-k 5
```

The runner sweeps five retrieval configurations and writes a timestamped JSON
to `benchmarks/results/enhanced_<YYYYMMDD_HHMMSS>.json`. The published headline
is the `query_expand` row.

## What the recipe does

For each question, fresh per question:

1. Ingest the haystack. Each session is reduced to its user turns, joined, and
   truncated to 512 characters, then embedded as one vector tagged with its
   `session_id`. (User-turns-only ingestion was the best strategy in prior
   ablations.)
2. Build the query. For `query_expand`, the question is extended with up to
   three entity keywords from `expand_query_fast`, plus preference terms from
   `extract_preferences` when the question is a preference question. Other
   configs differ here (temporal rerank, wider retrieve-then-trim, etc.).
3. Retrieve with `vmem.search(query, limit=5, hybrid=True)` (dense + BM25
   hybrid).
4. Score Recall@5: a hit if any `answer_session_id` is among the retrieved
   sessions' ids.

## Expected output (committed provenance)

The committed proof file is
`benchmarks/results/enhanced_20260413_133215.json`. Its five configurations:

| config           | Recall@5 | hits    |
|------------------|----------|---------|
| hybrid_baseline  | 96.6%    | 483/500 |
| query_expand     | 97.0%    | 485/500 |
| temporal_boost   | 96.6%    | 483/500 |
| combined_v2      | 97.0%    | 485/500 |
| wider_retrieval  | 96.2%    | 481/500 |

The published `query_expand` per-category breakdown:

| question type             | Recall@5 |
|---------------------------|----------|
| single-session-user       | 68/70    |
| multi-session             | 131/133  |
| single-session-preference | 27/30    |
| temporal-reasoning        | 127/133  |
| knowledge-update          | 78/78    |
| single-session-assistant  | 54/56    |

A fresh run reproduces these counts because retrieval here is deterministic
(fixed dataset, fixed ONNX weights, no sampling), so the result is independent
of the host it runs on.

## End-to-end reader runs on an OpenAI-compatible gateway (E-059)

Separate from the Recall@5 headline above. E-059 (see `docs/research-report.md`)
measures a large resident model as the product-mode reader, served by an
OpenAI-compatible gateway. Both runners take the same opt-in reader backend;
retrieval, prompts and every default are unchanged when it is not selected.
Runs go through the taOStask GPU queue; record the job or lease id with
`--taostask-ref`.

Command shape (placeholders in angle brackets; the token, if any, lives in an
environment variable and is never typed on the command line):

```bash
export READER_TOKEN=...          # only if the gateway needs a bearer token

# LongMemEval oracle, full 500. No judge shares the GPU with the resident
# reader: generation runs with --no-inline-judge (answers saved, correctness
# null, judging pending), then the two external judges score the saved answers
# in a separate slot. Each rescore writes its own file next to the input.
python benchmarks/longmemeval_runner.py --limit 500 --llm --no-inline-judge \
  --context product --reader-ctx-tokens 32768 \
  --llm-backend openai --llm-server-url http://<gateway-host>:<port> \
  --model qwen4 --reasoning-effort low --max-tokens 8192 --gen-temp 1.0 \
  --guidance-as-system --system-prefix-file <prefix.txt> \
  --api-key-env READER_TOKEN --endpoint-label <label> \
  --reader-timeout 1800 \
  --taostask-ref <job-or-lease-id> --out benchmarks/results/e059_lme_<arm>.json
python benchmarks/longmemeval_rescore.py benchmarks/results/e059_lme_<arm>.json \
  --rejudge-model qwen3:4b-instruct-2507
python benchmarks/longmemeval_rescore.py benchmarks/results/e059_lme_<arm>.json \
  --rejudge-model llama3.1:8b

# LoCoMo, full 1540 (product mode only; the inline self-judge is refused on
# this backend, so the two external judges run afterwards).
python benchmarks/locomo_runner.py --context product --reader-ctx-tokens 32768 \
  --no-inline-judge --timeout 1800 \
  --llm-backend openai --llm-server-url http://<gateway-host>:<port> \
  --model qwen4 --reasoning-effort low --max-tokens 8192 --gen-temp 1.0 \
  --guidance-as-system --system-prefix-file <prefix.txt> \
  --api-key-env READER_TOKEN --endpoint-label <label> \
  --taostask-ref <job-or-lease-id> --out benchmarks/results/e059_locomo_<arm>.json
python benchmarks/locomo_rescore.py benchmarks/results/e059_locomo_<arm>.json \
  --rejudge-model qwen3:4b-instruct-2507
python benchmarks/locomo_rescore.py benchmarks/results/e059_locomo_<arm>.json \
  --rejudge-model llama3.1:8b
```

`longmemeval_rescore.py` judges with the runner's own prompts and gate by
default (`--judge-protocol strict`). `--judge-protocol official` is planned: it needs
`benchmarks/longmemeval_official_judge.py`, which is not in the repo yet, so today it exits with an error telling you to use `strict`. The judge model is specified with
`--rejudge-model`; the tool points at the Ollama judge with `--judge-url`
(default `TAOSMD_OLLAMA_URL`), and never writes over its input: the output is
`<input>.rejudge.<model>.strict.json` unless `--out` is given. It records the
judge model, the Ollama digest when one is reported, the protocol and the sha256
of each judge prompt, and a summary with overall and per-type accuracy,
abstention accuracy and the false-abstention rate on answerable questions. If a
judge call fails it stops with exit 1; the same command continues from the first
unjudged row. Only rows with `schema_version` 2 and a saved `question_id` and
`gold_answer` can be rescored.

`--reasoning-effort` takes `off`, `low`, `high` or `xhigh` and is sent as the
top-level `reasoning_effort` field only when given. Per the E-059 amendment,
`--max-tokens` counts reasoning and answer together: 512 at `off`, 8192 at
`low`, 16384 at `high` and `xhigh`. Temperature is always sent from
`--gen-temp` (LongMemEval default 0.0, LoCoMo default 0.2) and recorded.
`--guidance-as-system` is also available on the default backends, so the
same-commit controls can use the same prompt shape.

What the results file records: `reader_provenance` (backend, endpoint with
the host replaced by `--endpoint-label`, model, reasoning_effort,
temperature, max_tokens, sha256 of the system prefix, guidance_as_system,
taostask_ref), per request `finish_reason`, `prompt_tokens`,
`completion_tokens`, `reasoning_tokens` (from
`usage.completion_tokens_details.reasoning_tokens`, else the character length
of `reasoning_content`, with the source named) and `answer_tokens`, and a
`reader_summary` with the empty-answer and `finish_reason=length` rates. An
arm with more than 2 percent of either is void (E-059 amendment 1). Only the
answer content is scored; `reasoning_content` never reaches a judge.
Each request also records `wall_ms` (client wall time) and, when the gateway
sends them, the `X-Taos-Queue-Wait-Ms`, `X-Taos-Upstream-Ms` and
`X-Taos-Job-Id` response headers as `queue_wait_ms`, `upstream_ms` and
`job_id` (null when absent). `reader_summary` reports p50 and p95 of
`upstream_ms` separately from p50 and p95 of `wall_ms`, so queue and model
swap time can be deducted from the cost figures.
`reader_summary` counts the requests that returned: a call that timed out or
failed is not in it. LongMemEval counts those in `answer_failures` and exits
1; LoCoMo counts them in `failed_qa`. Raise the timeouts above (`--timeout`
defaults to 120 s, `--reader-timeout` to 600 s) for long reasoning budgets.
Errors written to the log or the results file have the endpoint host
replaced by the label too.

Sampling fields: E-059 Stage 0 sends top_p, top_k, min_p and the presence and
repetition penalties explicitly with `--top-p`, `--top-k`, `--min-p`,
`--presence-penalty` and `--repetition-penalty`, each sent only when set so an
unset run's payload is byte-identical. In LoCoMo `--top-k` doubles as the
sampling top_k on the openai backend (product mode does not use it for
retrieval); in LongMemEval it exists only on the openai backend. Every returned
answer is checked for repetition loops (a 20-token window repeated five or more
times, or a repeating tail cut off by `finish_reason=length`) and
`reader_summary.loop_rate` reports the share. `--question-ids FILE` runs exactly
the listed ids in file order and refuses any id not in the dataset.

## Reproduction log

- 2026-04-13: original run, `enhanced_20260413_133215.json` (query_expand
  485/500 = 97.0%). This file is the committed provenance above.
- 2026-06-14: independent re-run from the pinned recipe on the project bench
  host (CPU, MiniLM ONNX), file `enhanced_20260614_175453.json`. It reproduces
  the committed proof exactly: `query_expand` = 485/500 = 97.0% Recall@5, with
  the same five-config table (baseline 96.6, query_expand 97.0, temporal_boost
  96.6, combined_v2 97.0, wider_retrieval 96.2) and the same per-category counts
  (knowledge-update 78/78, multi-session 131/133, temporal-reasoning 127/133,
  single-session-user 68/70, single-session-assistant 54/56,
  single-session-preference 27/30). The repo now reproduces its own headline.
