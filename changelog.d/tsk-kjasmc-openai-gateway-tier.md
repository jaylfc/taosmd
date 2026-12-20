### Fixed

- `CatalogPipeline.detect_best_tier()` now reaches tier 2 when the configured
  LLM backend is an OpenAI-compatible gateway, whatever the served model is
  called, so enrichment and crystallization run behind a gateway instead of
  falling back to the heuristic tier.
- `benchmarks/queue_oct2026.sh` no longer unloads a fixed list of models at the
  end of a chain. Each arm already unloads the reader and judge it loaded, so
  the chain no longer evicts models that another user has loaded on a shared server.
