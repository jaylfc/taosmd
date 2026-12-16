### Fixed
- Cross-encoder output-shape guard: an unsupported 2-D dim (e.g. (0, 3), (0, 5))
  is now reported before the empty check, so it is not masked as 'empty logits';
  (0, 1) still reports 'empty logits'.
- Every guard error path uses a safe output-name lookup with a fallback name, so
  a session with no outputs raises the guard's ValueError instead of IndexError.
- A scalar (0-D) output now gets its own clear message instead of the
  last_hidden_state text meant for 3-D outputs.
- Simplified `test_cross_encoder_rejects_empty_output_list` to use the shared
  mock-session helper.
