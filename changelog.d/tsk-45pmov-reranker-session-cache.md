### Changed

- The reranker model is loaded once per process and kept, instead of being loaded again for every search.

  WHY: each search that used the `bge-v2-m3` reranker opened the model from disk again, so every search paid the load time and simultaneous searches each held their own copy in memory.

  WHAT changed: searches that use the same model file and the same ONNX provider share one loaded model. Simultaneous first searches wait for a single load. If the model, its `model.onnx_data` file or a tokenizer file changes on disk, the next search loads the new version and drops the old one. A failed load is not remembered, so the next search tries again, and it is written to the log as a warning.

- Query and document pairs are scored up to 16 at a time instead of one by one.

### Fixed

- A reranker model that returns no output, or a different number of scores than it was given pairs, now stops with an error naming the model directory instead of an unclear one.

### How to use

Nothing to set; it applies to every search that uses the reranker. In Python, `taosmd.cross_encoder.get_cached_reranker(data_dir=...)` returns a reranker that uses the shared model. Set `batch_size = 1` on a `CrossEncoderReranker` to score one pair at a time as before.

### Upgrade notes

Restart the server after upgrading. The loaded model now stays in memory until the process ends, so a server that reranks holds it between searches.

### Known limitations

Pairs scored together are padded to the same length, which can change a score in its last digits, so two results that were almost tied may swap places. The speed gain has not been measured on real hardware yet.
