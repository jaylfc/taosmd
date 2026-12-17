### Changed

- Model fallbacks now come from one table, and the hardware probe recognises AMD and Intel GPUs.

  `taosmd/generator_profiles.py` gains `ROLE_DEFAULTS` and `resolve_role_default(role)`, and every place that used to hard-code a model name reads from it: `reflect`, `crystallize`, `query_expansion`, `enricher` and `catalog_npu` default to `qwen3:4b`, and `verify` to `qwen3:4b-instruct-2507`. The shipped defaults are the same as before. What changed is that they live in one place, and `enricher`, `catalog_npu` and `verify` are now valid roles in the `models` section of `config.json`, so they can be overridden like `reflect` already could, for example `{"models": {"verify": "my-verifier:latest"}}` or `taosmd.config.set_model_role("verify", "my-verifier:latest")`. `taosmd verify --model` still wins when given.

  The catalogue pipeline picks its enricher from the models Ollama reports using one ordered list, `CATALOG_MODEL_PREFERENCE` (`qwen3.5:9b`, `qwen3.5:27b`, any `qwen3.5`, any `qwen3`), through `select_catalog_model()`. The order reproduces the previous selection. The list is a module constant, not a config key. When the pipeline falls back to an rkllama NPU server it now uses the `catalog_npu` role instead of a hard-coded `qwen3:4b`.

  `taosmd.local_probe()`, which sizes the install to a hardware tier, now detects AMD GPUs (through `rocm-smi` or `amd-smi`, then `mem_info_vram_total` under `/sys/class/drm`) and Intel GPUs (through `xpu-smi`, then the same sysfs files), not only NVIDIA. Before, an AMD or Intel machine reported no GPU and was sized as CPU-only.

  Why: scattered model literals drifted apart and could not be overridden from config; this mirrors the same audit in taOS. Detecting a GPU does not by itself make an AMD or Intel card run the models: that still depends on the runtime (Ollama, ONNX Runtime) supporting it.
