taOSmd twin of the taOStask bypass audit (section 3):

- Cron now reads `llm_endpoint.url` and `llm_endpoint.backend` from config and passes them to `CatalogPipeline`; defaults to `http://localhost:11434` / `ollama` when unset.
- New config key `llm_endpoint` (with `url` and `backend`: `ollama` or `openai`) is read by all LLM callers (crystallize, reflect, query_expansion, session_catalog, catalog_pipeline) so taOS can point all of them at its gateway with one setting. The OpenAI-compatible backend already existed in `llm_complete` and is reused.
- New config key `embed_device` (`auto`, `cpu`, `cuda:N`) passed as `device=` to `SentenceTransformer` and mapped to ONNX Runtime provider for cross-encoder; `auto` keeps today's behaviour.
- Benchmarks: `promptx_chain.sh` and `queue_oct2026.sh` now unload only the models they loaded via `keep_alive=0` instead of bare `ollama stop` (which evicted other users' models). Added commented `taosctl gpu lease run` hook for when tsk-36udw4 lands. Historical `results/*/run_chain.sh` files are untouched (they are records).
