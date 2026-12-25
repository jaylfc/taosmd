### Fixed

- `CrystalStore` crystals now record the session's real start date in a new
  nullable `session_start` column (smallest turn timestamp, never the present
  time), added to `crystals.db` via a `crystals_session_start` migration so
  existing stores keep their rows and gain the column on next open.
- New `CrystalStore.search_words(query, limit, agents)` finds crystals from an
  ordinary question: the question's words are dropped below three characters,
  de-duplicated, quoted as FTS5 strings and ORed, ordered by FTS rank, so
  question marks, quotes, `AND`, `NEAR(` and `*` no longer break the search.
  `search()`, `recent()` and `get_session()` are unchanged.
Migration: reversible
