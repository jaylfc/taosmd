### Changed

- Search hits always carry a numeric `confidence` and a new `score_kind` field. Python `taosmd.search()`, HTTP `GET /search` and the MCP tool `memory_search` used to return `confidence: null` for a hit with no source score; it is now `0.0`. `score_kind` says what the number means: `graph` (knowledge-graph confidence), `cosine` (vector similarity), `bm25-rank` (keyword-search rank) or `none` (no score was available, which is the case where `confidence` is the `0.0` placeholder).

  Why: a `null` broke clients that sort or compare on confidence, and a bare number did not say whether it was a similarity, a graph confidence or a rank, which are not on the same scale and should not be compared directly.

  Breaking change: code that tested `confidence is None` to find unscored hits must test `score_kind == "none"` instead. An unscored hit now reads as `0.0`, which is below the agent-rules low-confidence threshold of 0.6, so agents following those rules treat it as low confidence rather than skipping the check. Hits that already had a score are unchanged apart from the extra field.
