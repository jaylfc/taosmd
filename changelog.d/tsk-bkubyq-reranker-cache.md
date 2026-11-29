### Added

- The cross-encoder reranker now keeps one ONNX session per process (keyed by resolved model file, execution provider and model mtime) and scores candidate pairs in batches of 16, so repeated searches reuse the loaded session instead of reloading the 2.2 GB model; reranked output is byte-identical to the one-pair-at-a-time behaviour.
