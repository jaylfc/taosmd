### Fixed

- Archive hits now return full content from data_json["content"] (or "text") instead of the summary, with text truncated to 2000 characters. source_score stays null (no 1/(1+rank) or bm25-rank score kind). _deduplicate drops archive hits whose source_id matches a vector hit's archive_span_id; KG citations of an archive span do not drop the archive row. Text precedence: data_json content > data_json text > summary > empty string.
