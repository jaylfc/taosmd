### Fixed

- Catalog tier detection now serves the configured or pinned memory model in
  preference to the first listed model: `taosmd/catalog_pipeline.py`
  `_openai_served_model` and the `/v1/models` fallback return the pinned
  model id when it is among the served models (gateway serving
  `["llama3:8b", "qwen3:4b"]` with `qwen3:4b` pinned returns `qwen3:4b`).
  The any-model `/v1/models` tier-2 fallback applies only to
  `llm_endpoint.backend == "openai"`; `backend=ollama` keeps the old qwen3
  /qwen3.5 name filter, so an Ollama answering `/v1/models` with no qwen
  models (e.g. `llama3.1:8b` plus `nomic-embed-text`) stays at tier 1
  instead of being promoted to tier 2 and naming an embedding model. The
  `detect_best_tier()` docstring now matches the code.
- The pinned memory model is read from the pipeline's own data_dir when choosing among served models, so a custom install's pin is honoured.
