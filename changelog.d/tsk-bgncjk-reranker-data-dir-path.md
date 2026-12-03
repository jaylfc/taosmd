### Fixed

- The reranker model path now honours the served data dir only when a role is explicitly configured: without a `models` section the relative default `models/cross-encoder-onnx` is passed through unchanged, and with `cross_encoder_path` set, `<data_dir>/<value>` is used when that models dir exists, otherwise the relative default is restored.
