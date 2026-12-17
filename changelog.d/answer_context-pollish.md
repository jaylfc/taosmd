### Fixed

- answer_context restore gate: dedup shadowed standalone hits by chosen block, not by rendered line, so two distinct hits that render the same line are both kept when they fit instead of the second being skipped merely because the first block shows that line.
- Ingest: a session_date longer than _FIELD_MAX_LEN is truncated and the truncation is recorded in the row's _sanitised_fields, alongside session_id and role.
- MCP memory_answer_context: the budget_tokens cap uses the shared MAX_BUDGET_TOKENS constant from taosmd.answer_context for both the check and the error message instead of a hard-coded 1,000,000.
- tests: deleted the duplicate test_reject_explicit_limit_over_max (it repeated test_reject_over_max_limit).
- tests: the restore-gate test now uses two semantically distinct hits (different provenance) that render the same line, so it discriminates block dedup from line dedup.
- tests: added a test asserting the MCP memory_answer_context cap error message interpolates MAX_BUDGET_TOKENS.
