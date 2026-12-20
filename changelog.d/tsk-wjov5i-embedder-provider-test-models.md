### Fixed

- Tests only, nothing changes for users: the embedder provider tests now use a temporary model folder instead of `models/minilm-onnx`, so they no longer depend on whether that model is downloaded or on the folder pytest is started from.
