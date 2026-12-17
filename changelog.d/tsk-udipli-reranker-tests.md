### Fixed
- Added missing contract tests for reranker model path resolution shared by
  `CrossEncoderReranker` and `recipes.ensure_reranker_model`:
  * (a) From a different CWD with an empty served `data_dir`, both the loader
    and setup now target the same absolute path under `<data_dir>/models/`.
  * (c) For a relative configured `cross_encoder_path`, both the model-present
    and model-absent cases resolve under the served `data_dir`, never under
    CWD or `$TAOSMD_DIR`.
- Existing tests `test_defaults_unchanged_without_config` and
  `test_reranker_uses_served_data_dir_path` updated to match the resolved
  absolute-path semantics introduced in PR #832.
