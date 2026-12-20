### Changed

- Archive hits returned by `retrieve()` and `taosmd.search` now carry the full turn text taken from the archived `data_json` (`content`, then `text`), falling back to the 80 character `summary` only when `data_json` has neither. `data_json` may arrive as a JSON string or an already-parsed dict, and a missing summary no longer raises. Before this, an archive hit only ever showed the short summary, so a long turn was cut mid-sentence in answers.
- Archive hit text is capped at `ARCHIVE_TEXT_MAX_CHARS` (2000 characters, exposed in `taosmd.retrieval`). Longer turns are cut to exactly the first 2000 characters.
- De-duplication in `retrieve()` is now source-aware. An archive hit is dropped when a vector hit's `archive_span_id` (read from the vector hit's own metadata, compared as strings so `123` equals `"123"`) is the archive hit's id, because the vector hit already carries that turn. A knowledge graph hit that cites the same span does not drop the archive hit. Archive hits with no matching vector row are kept.

### Removed

- The Jaccard word-overlap near-duplicate filter in `retrieve()` is gone, replaced by the span match above. Two hits with near-identical wording but different sources are now both returned. The `threshold` argument of the internal helper is kept for call compatibility and ignored.

### Fixed

- `tests/test_retrieval.py` now has an end-to-end test of the dedup and a truncation test that fail if either step is removed (they previously passed with the logic deleted).
- `tests/test_answer_context.py` still covers the lift of the verbatim turn from `data_json`, by feeding it the summary-form hit that older rows and remote sources send.

### Upgrade and rollback

No migration, restart or configuration change. Search results can now contain longer archive text (up to 2000 characters per hit), so callers with tight token budgets see larger hits. Roll back by reverting this change. Scoreless archive rows keep a null source score, as before.

### Known limitations

- The 2000 character cap is fixed, not configurable.
- Span dedup only applies to vector hits; archive rows of turns that were never embedded are always kept.
