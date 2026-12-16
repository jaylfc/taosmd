### Fixed
- The ONNX embedder loader no longer gives up and falls back to another embed
  mode because a model's `modules.json` is valid JSON of an unexpected shape
  (a dict, a list of strings, or `null`): it is treated as no module
  information, with one debug log line, and the model loads exactly as before
  the Dense guard existed. A Dense entry whose `out_features` cannot be read
  skips only the dimension check; the Dense guard itself still applies.
### Added
- Tests pinning the ONNX Dense-layer guard: a 384-to-384 Dense export without
  `sentence_embedding` and a Dense module with no `2_Dense/config.json` both
  refuse to load, and a Dense-inclusive export loads.
- Docs for fetching `mdbr-leaf-ir` now include the weights (`onnx/model.onnx_data`) via `--include "onnx/*"` and note that an export including the Dense layer and exposing `sentence_embedding` is required.
