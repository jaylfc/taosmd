### Fixed

- The embedder provider settings added in this release, `embedder_provider` and `embedder_gpu_mem_mb` in the `models` section of `config.json`, are now honoured on every path:
  - The data dir now reaches `VectorMemory` when the high-level API builds its stores (`taosmd.ingest`, `taosmd.search` and the HTTP and MCP servers built on them). Before, a data dir other than the default, set with `--data-dir` or `TAOSMD_DATA_DIR`, had its provider settings ignored and the default data dir's config read instead.
  - `embedder_gpu_mem_mb` written as a JSON integer (`"embedder_gpu_mem_mb": 4096`) is accepted. Only a string worked before; an integer was silently ignored.
  - A zero or negative `embedder_gpu_mem_mb` is ignored with a warning naming the value, instead of being passed on to ONNX Runtime.

  Example: `{"models": {"embedder_provider": "CUDAExecutionProvider", "embedder_gpu_mem_mb": 4096}}` in the data dir's `config.json`. The settings are read when the vector store is built, so restart `taosmd serve` (or the agent process) after changing them. An unavailable provider still falls back to CPU with one warning. This finishes the configurable ONNX provider work (fix-forward of PR #733, carried into master by PR #823).
