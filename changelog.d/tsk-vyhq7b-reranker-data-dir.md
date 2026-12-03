### Fixed
- A configured relative models.cross_encoder_path is no longer silently replaced by the default when its directory is absent under data_dir; the configured value is kept unchanged. api.search now passes the path the constructed reranker actually resolved to ensure_reranker_model, so the presence check, error message and loader agree.
