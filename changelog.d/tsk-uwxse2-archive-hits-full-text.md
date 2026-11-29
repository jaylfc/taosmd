### Fixed

- Archive hits now return full content from data_json["content"] (or "text") instead of the 80-character summary, with text truncated to 2000 characters. source_score is now 1.0/(1+rank) with score_kind="bm25-rank". _deduplicate drops archive hits whose source_id matches a vector hit's archive_span_id.
