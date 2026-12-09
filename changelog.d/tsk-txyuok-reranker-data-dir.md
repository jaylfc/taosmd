### Fixed
- Reranker model path is now resolved once under the served data dir and shared
  by CrossEncoderReranker and recipes.ensure_reranker_model, so setup and the
  loader never look in different directories. Resolution: an absolute
  configured cross_encoder_path is used as is; a relative configured value
  resolves under <data_dir> and is reported as absent at that resolved location
  if missing (never silently replaced by the default); with no config, search
  <data_dir>/models/cross-encoder-onnx, then $TAOSMD_DIR/models/cross-encoder-onnx,
  then the legacy working-directory path models/cross-encoder-onnx only if it
  holds a model; when none holds a model, the download or export target is
  <data_dir>/models/cross-encoder-onnx. api.search passes the resolved path to
  setup and never rebases it again.
