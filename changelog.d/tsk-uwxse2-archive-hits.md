### Fixed

- Archive FTS hits now serve the full turn text (truncated to 2000 chars) instead of the 80-character summary, carry a bm25-rank source_score, and are deduplicated away when a vector hit shares the same archive span id.
