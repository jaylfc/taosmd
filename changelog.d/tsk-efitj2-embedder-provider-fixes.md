### Fixed
- JSON boolean `embedder_gpu_mem_mb: true` now sets no gpu_mem_limit (boolean values rejected by get_model_role)
- Non-positive `embedder_gpu_mem_mb` values (<=0) now log a warning and are ignored
- ONNX embedder provider now retries with CPUExecutionProvider on failure before falling back to QMD, preserving the local embedder
- Default test is now hermetic: `data_dir` is explicitly passed to VectorMemory so provider config is read from the correct location
- Test mocking now uses `patch.dict` instead of `patch` with `create=True`, preventing sys.modules corruption and `KeyError: 'warnings'`
