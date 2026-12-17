Fix reranker session cache after master merge (PR #902)

- Fix cross-encoder output shape guard: empty output list now raises clear ValueError instead of IndexError
- Fix batched scoring with (batch, 2) logits: mock returns proper batched shape in tests
- Fix api.search session sharing: patch correct resolve_recipe_in_memory function
- De-duplicate _FILENAMES list in tests; derive from _TOKENIZER_CONFIG_FILES
- Add spiece.model to tokenizer config files fingerprint
- Make _load() atomic: assign session, tokenizer, lock under cache lock
- Add two-instance test verifying cache entry identity under concurrency
- Assert instance identity on load failure in test_load_failure_keeps_non_default_batch_size
