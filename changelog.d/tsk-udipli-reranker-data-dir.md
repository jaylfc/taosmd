### Fixed

- The reranker model is found no matter which directory taOSmd is started from.

  WHY: the default location, `models/cross-encoder-onnx`, was looked up in the current working directory. A server started by systemd, cron or another folder did not find a model that was installed, searched without reranking, and looked for setup in the wrong place.

  WHAT changed: search, the reranker and its setup step now agree on one directory. With nothing configured, the first of these that holds a model is used:
  1. `<data dir>/models/cross-encoder-onnx` (the data dir is `~/.taosmd` unless you moved it);
  2. `$TAOSMD_DIR/models/cross-encoder-onnx` (`~/taosmd` when unset);
  3. `models/cross-encoder-onnx` in the working directory, so existing setups keep working.

  If none holds a model, the first one is the expected location.

### Changed

- A relative `cross_encoder_path` in the `models` section of `config.json` is now relative to the data dir, not to the working directory. If no model is there, the reranker is reported as missing at that path; another location is never used in its place.

### How to use

Put the exported model in the data dir, for example:

    scripts/export_reranker_onnx.sh ~/.taosmd/models/cross-encoder-onnx

To keep it elsewhere, set an absolute path in `config.json`: `{"models": {"cross_encoder_path": "/srv/models/bge"}}`. In Python, `taosmd.generator_profiles.resolve_reranker_path(data_dir=...)` returns the directory in use.

### Upgrade notes

Only an install with a relative `cross_encoder_path` needs a change: make it absolute, or move the model under the data dir. The same absolute path also works if you roll back.

### Known limitations

The reranker still has to be exported once with the script above: its publisher provides no ready-made ONNX file, so taOSmd cannot download it.
