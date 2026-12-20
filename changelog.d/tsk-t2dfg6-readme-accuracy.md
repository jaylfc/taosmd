### Documentation

- README corrections, so the settings, HTTP API and performance sections say what the code does and what was measured.

  - **`embed_device` setting.** It covers the local sentence-transformers and ColBERT embedders and also the cross-encoder reranker. The reranker only uses it to choose CPU or CUDA: `cuda:N` does not pick GPU N there, `auto` means CPU, and a configured `cross_encoder_provider` role wins.
  - **`POST /ingest`.** `session_id`, `turn_index` and `session_date` now show their types. A `session_id` over 200 characters or with control characters is left out of the stored turn.
  - **`/controls`.** GET returns `settings` and `schema`; POST returns `settings` and `errors`. A POST with any rejected value returns 400 but still saves the valid ones, so a client should read `settings` from the reply instead of assuming nothing changed.
  - **BEAM at 1M tokens.** The README now gives the original measurement, 37.5% (75/200, F-014), beside the hardened re-run, 40.0% (80/200, E-017). Both are in `docs/research-report.md`.
  - **Numbers removed.** 0.3ms per embed (also in AGENTS.md), 72% fact-extraction recall and 17s per turn had no results file behind them in the research report or the benchmarks page. They come back only if measured and recorded.

### Upgrade notes

Documentation only: no code, setting or default changed.
