### Fixed

- ONNX embedder: missing model file now degrades to fallback (QMD) instead of raising during init; broken files that are present (e.g. Git LFS pointer, corrupt protobuf) still fail loudly. Also set `model_file` once in the ONNX init path.
