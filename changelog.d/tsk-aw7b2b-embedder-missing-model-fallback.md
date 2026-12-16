### Fixed

- ONNX embedder: a missing model file degrades to fallback (QMD) instead of raising during init, and a Git LFS pointer warns, naming the file, and falls back (the shipped #634 behaviour; the CPU retry applies the same check). A corrupt model file that is present still fails loudly. The CPU retry imports onnxruntime and the tokenizer itself, so a config error before the first imports gets a real CPU retry. Also set `model_file` once in the ONNX init path.
