### Fixed

- answer_context hardening: the default hit limit is clamped to MAX_LIMIT
  instead of being rejected for large budgets, library calls impose no upper
  bound on budget_tokens (HTTP and MCP cap at 1,000,000), session ids are
  never shortened or rewritten at ingest -- ids with control characters or
  over 200 characters are left out and noted in _sanitised_fields -- and
  rendered role lines and session headings neutralise control and
  bidirectional characters (U+2028, U+2029, U+0085, U+202A-U+202E,
  U+2066-U+2069) while the archive line keeps the original values exactly.
