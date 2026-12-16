### Fixed
- KG hit adaptation (`_adapt_kg`) now accepts only `outgoing` and `incoming`
  direction values. For a known direction, `metadata.entity` is the subject id
  ('outgoing') or the object id ('incoming'); for an unknown or absent direction
  it is None, and no anchor side is guessed. The fallback `source_id` reuses the
  computed predicate local instead of rereading the row. The only reader of KG
  `source_id` is the RRF merge key (`source:source_id`) in retrieval.py;
  answer_context, claims and the http, mcp and remote layers do not key on it.
  Rows with an unknown or absent direction are still returned, and only their
  metadata.entity is None.
