### Added

- The cross-encoder reranker reuses one ONNX session per (model file, provider) per process and scores query-document pairs in batches (default 16, configurable with `batch_size`; batch size 1 keeps the one-pair-at-a-time scoring path). Tokenisation is guarded per cached session for thread safety, and a changed model file, `model.onnx_data` sidecar, or tokenizer file triggers a reload that replaces the old cached session.
