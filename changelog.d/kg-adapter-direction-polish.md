### Fixed
- KG hit adaptation (`_adapt_kg`) now accepts only `outgoing` and `incoming`
  direction values. Unknown or absent direction is no longer folded into
  incoming and never guesses the anchor entity: `metadata.entity` echoes the
  row's own direction field when present, otherwise None. The fallback
  `source_id` reuses the computed predicate local instead of rereading the
  row. The only reader of KG `source_id` is the RRF merge key
  (`source:source_id`) in retrieval.py; answer_context, claims and the http,
  mcp and remote layers do not key on it.
